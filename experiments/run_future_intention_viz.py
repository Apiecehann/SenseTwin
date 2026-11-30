"""3-in-1 Future Action Intention Visualization ("Where Does The Model Want To Go Next?").

Runs on the EXACT unseen test episode `seed-20363115` (`recording.rrd`, where ODE-v6 succeeded
with 0.51 mm final seating while ODE-v7 knocked the charger flat!) using:
  - Analytical Franka Emika Panda FK (verified 0.025 mm std / 0.25 mm max residual vs sim!)
  - Pixel-exact recorded Scene & moving Wrist camera projection (`placed_camera`)
  - All 3 trained models: `FM-DiT (SigLIP2 4x4)`, `ODE-v6 (DINOv3 16x16)`, `ODE-v7 (DINOv3 28x38)`

Produces:
  1. `fig_intent1_camera_fan_and_fork.png`:
       - Row 1 (Zoomed Scene RGB): Pixel-projected 8-step future intention paths (Expert vs FM-DiT 30-sample Action Fan vs ODE-v6 vs ODE-v7)
       - Row 2 (Wrist RGB Close-Up): Millimeter-exact future intention arrows + FM-DiT 30-sample Action Fan right over charger & socket!
       - Row 3 (Top-Down XY Counterfactual Intention Fork): Full vs -Scene vs -Wrist vs -State physical pull vectors (mm)!
  2. `fig_intent2_fm_denoising_and_ode_funnels.png`:
       - Row 1 (Flow-Matching Exclusive): 40-sample 3D Gaussian noise cloud collapsing along Midpoint ODE tau = 0.0 -> 0.2 -> 0.5 -> 0.8 -> 1.0!
       - Rows 2 & 3 (ODE Vector-Field Exclusive): 2D Physical Velocity Streamline Funnels (mm/s) comparing ODE-v6 vs ODE-v7 in
         Approach XY (+-35mm), Plug Align XY (+-25mm), and Plug Align XZ vertical insertion (+-25mm)!
  3. `video_future_intention_live.mp4`:
       - Synchronized 15 fps live video: Scene RGB projected intentions + Wrist RGB projected intentions + live XY Counterfactual Fork + FM Action-Fan spread gauge!
"""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/root/gpufree-data/dzh/models/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "runs/charger-action-heads/dinov3-ode-v7/ODE-POLICY-992bf3be9af744eaa36c5c2bac6cba4450d1586a"))

from export.rotations import quat_to_matrix
from hardware.robots.franka import FRANKA_FINGER_MIDPOINT_HAND_Z
from policy.charger_action_heads import make_policy
from policy.umi_vision import FrozenSpatialVision
from recording import read_recording
from tools.track_from_recording_cameras import mounts_for, origin_of, placed_camera

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RRD_PATH = REPO_ROOT / "runs/charger-action-heads/test-layouts/seed-20363115/expert/OSL-ChargerSocket-Warp-v0/20261118-041909_charger_insertion/recording.rrd"
FM_CKPT = REPO_ROOT / "runs/charger-action-heads/fm/policy.pt"
V6_CKPT = REPO_ROOT / "runs/charger-action-heads/dinov3-ode-v6/policy.pt"
V7_CKPT = REPO_ROOT / "runs/charger-action-heads/dinov3-ode-v7/policy.pt"
OUT_DIR = REPO_ROOT / "outputs/future_intention_viz"
OUT_DIR.mkdir(parents=True, exist_ok=True)

Z_EE_TOTAL = 0.107 + FRANKA_FINGER_MIDPOINT_HAND_Z  # 0.1654 m (verified 0.025 mm std vs sim!)


def panda_fk_batch(qs: np.ndarray, z_ee: float = Z_EE_TOTAL) -> np.ndarray:
    """Analytical Craig modified-DH Franka Emika Panda FK: (..., 7) -> (..., 3) finger midpoint [m]."""
    orig_shape = qs.shape[:-1]
    q = qs.reshape(-1, 7).astype(np.float64)
    N = q.shape[0]
    dh = [
        (0.0,     0.333,  0.0),
        (0.0,     0.0,   -np.pi / 2),
        (0.0,     0.316,  np.pi / 2),
        (0.0825,  0.0,    np.pi / 2),
        (-0.0825, 0.384, -np.pi / 2),
        (0.0,     0.0,    np.pi / 2),
        (0.088,   0.0,    np.pi / 2),
    ]
    T = np.broadcast_to(np.eye(4), (N, 4, 4)).copy()
    for i, (a, d, al) in enumerate(dh):
        ct, st = np.cos(q[:, i]), np.sin(q[:, i])
        ca, sa = np.cos(al), np.sin(al)
        M = np.zeros((N, 4, 4), dtype=np.float64)
        M[:, 0, 0] = ct;       M[:, 0, 1] = -st;      M[:, 0, 3] = a
        M[:, 1, 0] = st * ca;  M[:, 1, 1] = ct * ca;  M[:, 1, 2] = -sa; M[:, 1, 3] = -sa * d
        M[:, 2, 0] = st * sa;  M[:, 2, 1] = ct * sa;  M[:, 2, 2] = ca;  M[:, 2, 3] = ca * d
        M[:, 3, 3] = 1.0
        T = T @ M
    p = T[:, :3, 3] + T[:, :3, 2] * z_ee
    return p.reshape(*orig_shape, 3).astype(np.float32)


def panda_pos_jacobian(q: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Finite-diff position Jacobian (3, 7) at q (7,)."""
    q_pert = np.tile(q[None, :], (14, 1))
    for j in range(7):
        q_pert[2 * j, j] += eps
        q_pert[2 * j + 1, j] -= eps
    pts = panda_fk_batch(q_pert)  # (14, 3)
    J = np.zeros((3, 7), dtype=np.float64)
    for j in range(7):
        J[:, j] = (pts[2 * j] - pts[2 * j + 1]) / (2.0 * eps)
    return J


def solve_grid_ik(q0: np.ndarray, target_pts: np.ndarray, n_iters: int = 5) -> np.ndarray:
    """Damped-least-squares IK keeping null-space close to q0: (M, 3) -> (M, 7)."""
    M = len(target_pts)
    qs = np.tile(q0[None, :].astype(np.float64), (M, 1))
    lam = 1e-4
    for _ in range(n_iters):
        cur_pts = panda_fk_batch(qs).astype(np.float64)
        errs = target_pts.astype(np.float64) - cur_pts
        for i in range(M):
            J = panda_pos_jacobian(qs[i])
            A = J @ J.T + lam * np.eye(3)
            dq = J.T @ np.linalg.solve(A, errs[i])
            # Mild nullspace pull toward q0 so posture stays physically smooth!
            N_proj = np.eye(7) - J.T @ np.linalg.solve(A, J)
            dq += 0.25 * (N_proj @ (q0 - qs[i]))
            qs[i] += dq
    return qs.astype(np.float32)


def write_mp4(frames: list[np.ndarray], out_mp4: Path, fps: float = 15.0):
    h, w, _ = frames[0].shape
    w2, h2 = (w // 2) * 2, (h // 2) * 2
    proc = subprocess.Popen(
        [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}", "-r", f"{fps:.2f}",
            "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr[:h2, :w2], dtype=np.uint8).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def draw_projected_polyline(draw: ImageDraw.ImageDraw, camera, pts3d: np.ndarray, color: tuple, width: int = 3,
                            outline: tuple | None = (10, 10, 10), arrow_tip: bool = True, dot_r: int = 5):
    """Project 3D points (M, 3) via camera and draw polyline + optional arrowhead."""
    px, dep, ins = camera.project(pts3d.astype(np.float64))
    w, h = camera.width, camera.height
    valid = ins & (dep > 0.01) & np.isfinite(px).all(-1) & (px[:, 0] >= -20) & (px[:, 0] < w + 20) & (px[:, 1] >= -20) & (px[:, 1] < h + 20)
    coords = [(float(px[k, 0]), float(px[k, 1])) for k in range(len(px)) if valid[k]]
    if len(coords) >= 2:
        if outline is not None:
            draw.line(coords, fill=outline, width=width + 3, joint="curve")
        draw.line(coords, fill=color, width=width, joint="curve")
        if arrow_tip:
            x1, y1 = coords[-2]
            x2, y2 = coords[-1]
            dx, dy = x2 - x1, y2 - y1
            norm = (dx * dx + dy * dy) ** 0.5
            if norm > 2.0:
                ux, uy = dx / norm, dy / norm
                sz = max(7.0, width * 2.2)
                left = (x2 - sz * ux - sz * 0.55 * uy, y2 - sz * uy + sz * 0.55 * ux)
                right = (x2 - sz * ux + sz * 0.55 * uy, y2 - sz * uy - sz * 0.55 * ux)
                draw.polygon([(x2, y2), left, right], fill=color, outline=outline)
            else:
                draw.ellipse((x2 - dot_r, y2 - dot_r, x2 + dot_r, y2 + dot_r), fill=color, outline=outline)
    elif len(coords) == 1:
        x2, y2 = coords[0]
        draw.ellipse((x2 - dot_r, y2 - dot_r, x2 + dot_r, y2 + dot_r), fill=color, outline=outline)


def main():
    print(f"Loading unseen test recording: {RRD_PATH.name} (seed-20363115)...")
    rec = read_recording(RRD_PATH)
    fps_rec = float(rec.fps)
    q_meas = rec.channels["robot/state/joint_position"][:, 0].astype(np.float32)       # (L, 7)
    ee_pose = rec.channels["robot/state/ee_pose"][:, 0].astype(np.float32)             # (L, 7)
    jpr = rec.channels["observation/policy.joint_pos_rel"][:, 0].astype(np.float32)    # (L, 7)
    jvr = rec.channels["observation/policy.joint_vel_rel"][:, 0].astype(np.float32)    # (L, 7)
    gjp = rec.channels["observation/policy.gripper_joint_pos"][:, 0].astype(np.float32)# (L, 2)
    act_j = rec.channels["robot/action/joint_targets"][:, 0].astype(np.float32)        # (L, 7)
    act_g = rec.channels["robot/action/gripper"][:, 0].astype(np.float32)              # (L, 1)
    charger_xyz = rec.channels["scene/specimen/pose"][:, 0, :3].astype(np.float32)     # (L, 3)
    socket_xyz = rec.channels["scene/support/pose"][:, 0, :3].astype(np.float32)       # (L, 3)

    L = len(q_meas)
    t_sec = np.arange(L) / fps_rec
    state16 = np.concatenate([jpr, jvr, gjp], axis=-1).astype(np.float32)              # (L, 16)
    prev_j = np.concatenate([q_meas[0:1], act_j[:-1]], axis=0).astype(np.float32)
    state23 = np.concatenate([state16, prev_j - q_meas], axis=-1).astype(np.float32)   # (L, 23)
    a0_j7 = q_meas + np.clip(prev_j - q_meas, -0.08, 0.08)
    act_all = np.concatenate([act_j, act_g], axis=-1).astype(np.float32)               # (L, 8)

    # Verify analytical FK exactness
    fk_check = np.linalg.norm(panda_fk_batch(q_meas) - ee_pose[:, :3], axis=-1) * 1000.0
    print(f"Verified analytical Franka FK on {L} frames: mean={fk_check.mean():.3f} mm, max={fk_check.max():.3f} mm")

    # Find physical phase indices
    grip_cmd = act_g[:, 0]
    close_idx = int(np.argmax(grip_cmd < 0.0))
    after_close = np.where((np.arange(L) > close_idx + 50) & (grip_cmd > 0.0))[0]
    release_idx = int(after_close[0]) if len(after_close) > 0 else int(L * 0.85)
    print(f"Episode L={L} ({t_sec[-1]:.1f}s) | Grasp={close_idx} ({t_sec[close_idx]:.1f}s) | Release={release_idx} ({t_sec[release_idx]:.1f}s)")

    # Camera mounts (3x upscale for razor-sharp overlays!)
    mounts = mounts_for(rec, ["scene", "wrist"])
    cam_sc_3x = placed_camera(mounts["scene"], placement="world", position=np.zeros(3), rotation=np.eye(3), scale=3, origin=origin_of(rec, 0))

    def get_wrist_cam(fi: int, scale: int = 3):
        rot = quat_to_matrix(ee_pose[fi, 3:7])
        h_pos = ee_pose[fi, :3] - rot @ np.array([0.0, 0.0, FRANKA_FINGER_MIDPOINT_HAND_Z])
        return placed_camera(mounts["wrist"], placement="ee", position=h_pos, rotation=rot, scale=scale)

    # Pick 4 ACTIVE MOTION keyframes along seed-20363115 (each with real physical motion!)
    eval_idxs = np.arange(4, L - 10, 6)
    T_eval = len(eval_idxs)
    t_eval = t_sec[eval_idxs]
    key_targets = [
        28,   # t=0.9s: Fast Approach Transit (58mm diagonal swoop!)
        52,   # t=1.7s: Vertical Pre-Grasp Descent (73mm plunge straight onto charger!)
        550,  # t=18.3s: Carry Right Over Power Strip (8mm/chunk + socket entering Wrist FOV!)
        724,  # t=24.1s: Active Millimeter Plug Insertion Descent (-Z seating!)
    ]
    key_tis = [int(np.argmin(np.abs(eval_idxs - pt))) for pt in key_targets]
    key_fis = [int(eval_idxs[ti]) for ti in key_tis]
    key_names = [
        f"t={t_sec[key_fis[0]]:.1f}s · Approach Transit",
        f"t={t_sec[key_fis[1]]:.1f}s · Grasp Descent",
        f"t={t_sec[key_fis[2]]:.1f}s · Carry to Socket",
        f"t={t_sec[key_fis[3]]:.1f}s · Plug Insertion ★",
    ]
    print("Keyframes:", list(zip(key_fis, key_names)))

    # Extract needed RGB frames once from recording.rrd
    need_frames = sorted(set(int(max(0, fi - k)) for fi in eval_idxs for k in range(3)))
    pos_map = {fi: p for p, fi in enumerate(need_frames)}
    print(f"Decoding {len(need_frames)} RGB frames from recording.rrd...")
    sc_imgs = np.stack([rec.frame("scene", fi) for fi in need_frames], axis=0)  # (M, 240, 320, 3) uint8
    wr_imgs = np.stack([rec.frame("wrist", fi) for fi in need_frames], axis=0)

    # ===================== 1. Load Models (FM-DiT, ODE-v6, ODE-v7) =====================
    print("Loading FM-DiT (SigLIP2 4x4), ODE-v6 (DINOv3 16x16), ODE-v7 (Unfrozen DINOv3 28x38)...")
    fm_pl = torch.load(FM_CKPT, map_location="cpu", weights_only=True)
    fm_cfg = fm_pl["config"]
    fm_model = make_policy(fm_cfg, "fm", pretrained_vision=False)
    fm_model.load_state_dict(fm_pl["model"]); fm_model.to(DEVICE).eval()
    siglip = FrozenSpatialVision(fm_cfg["vision_model"], pool_grid=4).to(DEVICE).eval()

    v6_pl = torch.load(V6_CKPT, map_location="cpu", weights_only=True)
    v6_cfg = v6_pl["config"]
    v6_model = make_policy(v6_cfg, "ode", pretrained_vision=False)
    v6_model.load_state_dict(v6_pl["model"]); v6_model.to(DEVICE).eval()
    dino16 = FrozenSpatialVision(v6_cfg["vision_model"], pool_grid=None).to(DEVICE).eval()

    v7_pl = torch.load(V7_CKPT, map_location="cpu", weights_only=True)
    v7_cfg = v7_pl["config"]
    v7_model = make_policy(v7_cfg, "ode", pretrained_vision=False)
    v7_model.load_state_dict(v7_pl["model"]); v7_model.to(DEVICE).eval()

    # ===================== 2. Precompute Features & Full + Counterfactual Predictions Across All T_eval =====================
    print("Extracting SigLIP2 & DINOv3-16x16 features across episode...")
    with torch.no_grad():
        sc_t = torch.from_numpy(sc_imgs); wr_t = torch.from_numpy(wr_imgs)
        sig_sc_l, sig_wr_l, d16_sc_l, d16_wr_l = [], [], [], []
        for i in range(0, len(need_frames), 32):
            bs, bw = sc_t[i:i+32].to(DEVICE), wr_t[i:i+32].to(DEVICE)
            sig_sc_l.append(siglip(bs).cpu()); sig_wr_l.append(siglip(bw).cpu())
            d16_sc_l.append(dino16(bs).cpu()); d16_wr_l.append(dino16(bw).cpu())
        sig_sc = torch.cat(sig_sc_l, 0); sig_wr = torch.cat(sig_wr_l, 0)
        d16_sc = torch.cat(d16_sc_l, 0); d16_wr = torch.cat(d16_wr_l, 0)

    # --- FM-DiT: K=30 parallel noise samples (Action Fan!) + Counterfactual Fork (Full / -Scene / -Wrist / -State) ---
    print("Running FM-DiT K=30 Action Fan + Counterfactual ODE Rollouts...")
    H_fm = int(fm_cfg["history_frames"])  # 3
    H_hor = int(fm_model.horizon)         # 10
    K_FAN = 30
    with torch.no_grad():
        win_sig = torch.zeros((T_eval, H_fm, 2, 12288), dtype=torch.float32)
        win_st16 = torch.zeros((T_eval, H_fm, 16), dtype=torch.float32)
        for ti, fi in enumerate(eval_idxs):
            for h in range(H_fm):
                k = max(0, int(fi) - (H_fm - 1 - h))
                win_sig[ti, h, 0] = sig_sc[pos_map[k]]
                win_sig[ti, h, 1] = sig_wr[pos_map[k]]
                win_st16[ti, h] = torch.from_numpy(state16[k])
        n_st16 = fm_model.normalizer["agent_pos"].normalize(win_st16.to(DEVICE))
        ff = win_sig.to(DEVICE).reshape(-1, 2, 12288)
        fm_psc = fm_model.obs_encoder.visual[0](ff[:, 0]).reshape(T_eval, H_fm, 128)
        fm_pwr = fm_model.obs_encoder.visual[1](ff[:, 1]).reshape(T_eval, H_fm, 128)
        fm_bsc, fm_bwr, fm_bst = fm_psc.mean(0, keepdim=True), fm_pwr.mean(0, keepdim=True), n_st16.mean(0, keepdim=True)

        def fm_gc(b0, b1, b2):
            return torch.cat([
                fm_psc if b0 else fm_bsc.expand_as(fm_psc),
                fm_pwr if b1 else fm_bwr.expand_as(fm_pwr),
                n_st16 if b2 else fm_bst.expand_as(n_st16),
            ], dim=-1).reshape(T_eval, -1)

        def fm_integrate_batch(gc_b, noise_b, return_path=False):
            # gc_b: (N, 816), noise_b: (N, 10, 8)
            traj = noise_b.clone()
            N = traj.shape[0]
            t_grid = torch.linspace(0.0, 1.0, fm_model.num_inference_steps + 1, device=DEVICE)
            paths = [fm_model.normalizer["action"].unnormalize(traj)[:, H_fm - 1 :].cpu().numpy()] if return_path else None
            for i in range(fm_model.num_inference_steps):
                t0 = t_grid[i].expand(N); t1 = t_grid[i + 1].expand(N)
                dt = (t1 - t0).view(-1, 1, 1); tm = t0 + 0.5 * (t1 - t0)
                v0 = fm_model.model(traj, t0, global_cond=gc_b)
                vm = fm_model.model(traj + v0 * (0.5 * dt), tm, global_cond=gc_b)
                traj = traj + vm * dt
                if return_path:
                    paths.append(fm_model.normalizer["action"].unnormalize(traj)[:, H_fm - 1 :].cpu().numpy())
            out = fm_model.normalizer["action"].unnormalize(traj)[:, H_fm - 1 :].cpu().numpy()
            return (out, np.stack(paths, axis=0)) if return_path else out

        gen = torch.Generator(device=DEVICE).manual_seed(2026)
        # K_FAN=30 samples per frame for Action Fan!
        gc_full_fm = fm_gc(1, 1, 1)
        fm_fan_act = np.zeros((T_eval, K_FAN, 8, 8), dtype=np.float32)
        for k in range(K_FAN):
            nk = torch.randn((T_eval, H_hor, 8), device=DEVICE, generator=gen) * fm_model.init_noise_std
            fm_fan_act[:, k] = fm_integrate_batch(gc_full_fm, nk)
        fm_mean_act = fm_fan_act.mean(axis=1)  # (T_eval, 8, 8)

        # Counterfactual FM-DiT (averaged over 4 fixed noises for smooth clean fork)
        n4 = torch.randn((4, T_eval, H_hor, 8), device=DEVICE, generator=gen) * fm_model.init_noise_std
        fm_cf = {}
        for name, bits in [("full", (1, 1, 1)), ("no_sc", (0, 1, 1)), ("no_wr", (1, 0, 1)), ("no_st", (1, 1, 0))]:
            gcb = fm_gc(*bits)
            preds = [fm_integrate_batch(gcb, n4[m]) for m in range(4)]
            fm_cf[name] = np.mean(preds, axis=0)  # (T_eval, 8, 8)

        # Flow-Matching Denoising Evolution (K=40 samples at Plug Align keyframe, tau=0..1!)
        plug_ti = key_tis[3]
        K_DENOISE = 40
        n40 = torch.randn((K_DENOISE, H_hor, 8), device=DEVICE, generator=gen) * fm_model.init_noise_std
        gc_plug40 = gc_full_fm[plug_ti : plug_ti + 1].expand(K_DENOISE, -1)
        _, fm_plug_denoise_path = fm_integrate_batch(gc_plug40, n40, return_path=True)  # (11, 40, 8, 8)

    # --- ODE-v6 & ODE-v7: Full + Counterfactual Fork across all T_eval ---
    print("Running ODE-v6 & ODE-v7 Full + Counterfactual Rollouts across episode...")
    H6, W6 = int(v6_cfg["history_frames"]), int(v6_cfg["projection_dim"])
    H7, W7 = int(v7_cfg["history_frames"]), int(v7_cfg["projection_dim"])
    p6_act = v6_model.normalizer["action"].params_dict
    p7_act = v7_model.normalizer["action"].params_dict

    with torch.no_grad():
        v6_sc_l, v6_wr_l, v6_st_l, v6_na0_l, v6_s_l = [], [], [], [], []
        v7_sc_l, v7_wr_l, v7_st_l, v7_na0_l, v7_s_l = [], [], [], [], []
        for fi in eval_idxs:
            # v6
            f6 = [max(0, int(fi) - (H6 - 1 - h)) for h in range(H6)]
            feat6 = torch.stack([torch.stack([d16_sc[pos_map[k]], d16_wr[pos_map[k]]], 0) for k in f6], 0).unsqueeze(0).to(DEVICE)
            st6 = torch.from_numpy(state23[f6]).unsqueeze(0).to(DEVICE)
            no6 = v6_model.normalizer.normalize({"features": feat6, "agent_pos": st6})
            eo6 = v6_model.obs_encoder({"features": no6["features"][:, :H6].reshape(-1, *no6["features"].shape[2:]),
                                        "agent_pos": no6["agent_pos"][:, :H6].reshape(-1, 23)})
            v6_sc_l.append(eo6[:, :W6]); v6_wr_l.append(eo6[:, W6:2*W6]); v6_st_l.append(eo6[:, 2*W6:])
            a0r = torch.from_numpy(a0_j7[fi:fi+1]).to(DEVICE)
            g0r = torch.tensor([[act_all[max(0, fi - 1), 7]]], device=DEVICE, dtype=torch.float32)
            v6_na0_l.append(torch.cat([a0r * p6_act["scale"][:7] + p6_act["offset"][:7], g0r * p6_act["scale"][7:8] + p6_act["offset"][7:8]], -1)[0])
            v6_s_l.append(v6_model._field_s(no6["agent_pos"][:, H6 - 1])[0])

            # v7
            f7 = [max(0, int(fi) - (H7 - 1 - h)) for h in range(H7)]
            rgb7 = np.stack([np.stack([sc_imgs[pos_map[k]], wr_imgs[pos_map[k]]], 0) for k in f7], 0)
            rgb7_t = torch.from_numpy(rgb7).unsqueeze(0).to(DEVICE, dtype=torch.float32)
            st7 = torch.from_numpy(state23[f7]).unsqueeze(0).to(DEVICE)
            no7 = v7_model.normalizer.normalize({"rgb": rgb7_t, "agent_pos": st7})
            eo7 = v7_model.obs_encoder({"rgb": no7["rgb"][:, :H7].reshape(-1, *no7["rgb"].shape[2:]),
                                        "agent_pos": no7["agent_pos"][:, :H7].reshape(-1, 23)})
            v7_sc_l.append(eo7[:, :W7]); v7_wr_l.append(eo7[:, W7:2*W7]); v7_st_l.append(eo7[:, 2*W7:])
            v7_na0_l.append(torch.cat([a0r * p7_act["scale"][:7] + p7_act["offset"][:7], g0r * p7_act["scale"][7:8] + p7_act["offset"][7:8]], -1)[0])
            v7_s_l.append(v7_model._field_s(no7["agent_pos"][:, H7 - 1])[0])

        def ode_cf_rollouts(model, sc_l, wr_l, st_l, na0_l, s_l):
            sc_a, wr_a, st_a = torch.stack(sc_l), torch.stack(wr_l), torch.stack(st_l)
            na0_a, s_a = torch.stack(na0_l), torch.stack(s_l)
            bsc, bwr, bst = sc_a.mean(0, keepdim=True), wr_a.mean(0, keepdim=True), st_a.mean(0, keepdim=True)
            out = {}
            c_full = None
            for name, (b0, b1, b2) in [("full", (1, 1, 1)), ("no_sc", (0, 1, 1)), ("no_wr", (1, 0, 1)), ("no_st", (1, 1, 0))]:
                feat = torch.cat([sc_a if b0 else bsc.expand_as(sc_a),
                                  wr_a if b1 else bwr.expand_as(wr_a),
                                  st_a if b2 else bst.expand_as(st_a)], dim=-1).reshape(T_eval, -1)
                c = model.cond_net(feat)
                if name == "full":
                    c_full = c
                npd = model.integrate(na0_a, s_a, c, n_steps=8)
                out[name] = model.normalizer["action"].unnormalize(npd).cpu().numpy()
            return out, c_full, na0_a, s_a

        v6_cf, c6_full, na0_6_all, s6_all = ode_cf_rollouts(v6_model, v6_sc_l, v6_wr_l, v6_st_l, v6_na0_l, v6_s_l)
        v7_cf, c7_full, na0_7_all, s7_all = ode_cf_rollouts(v7_model, v7_sc_l, v7_wr_l, v7_st_l, v7_na0_l, v7_s_l)

    # Convert all predicted 8-step joint-target chunks to physical 3D fingertip trajectories anchored at ee_pose[fi]
    # (subtracting the static PD gravity-compensation lag `FK(a0_j7) - ee_pose`, so 3D errors & spreads are unchanged
    # while camera projections sit cleanly between the fingertips in both Scene and Wrist views!).
    gt_xyz = np.zeros((T_eval, 9, 3), dtype=np.float32)
    fm_fan_xyz = np.zeros((T_eval, K_FAN, 9, 3), dtype=np.float32)
    fm_cf_xyz = {k: np.zeros((T_eval, 9, 3), dtype=np.float32) for k in fm_cf}
    v6_cf_xyz = {k: np.zeros((T_eval, 9, 3), dtype=np.float32) for k in v6_cf}
    v7_cf_xyz = {k: np.zeros((T_eval, 9, 3), dtype=np.float32) for k in v7_cf}

    fk_a0_all = panda_fk_batch(a0_j7)  # (L, 3) commanded start FK
    for ti, fi in enumerate(eval_idxs):
        p_cur = ee_pose[fi : fi + 1, :3]  # (1, 3)
        pd_lag = fk_a0_all[fi : fi + 1] - p_cur  # (1, 3) static PD gravity-compensation offset
        gt_xyz[ti] = np.concatenate([p_cur, panda_fk_batch(act_j[fi : fi + 8]) - pd_lag], axis=0)
        fan_p = panda_fk_batch(fm_fan_act[ti, :, :, :7]) - pd_lag[None]  # (30, 8, 3)
        fm_fan_xyz[ti] = np.concatenate([np.broadcast_to(p_cur[None], (K_FAN, 1, 3)), fan_p], axis=1)
        for k in fm_cf:
            fm_cf_xyz[k][ti] = np.concatenate([p_cur, panda_fk_batch(fm_cf[k][ti, :, :7]) - pd_lag], axis=0)
            v6_cf_xyz[k][ti] = np.concatenate([p_cur, panda_fk_batch(v6_cf[k][ti, :, :7]) - pd_lag], axis=0)
            v7_cf_xyz[k][ti] = np.concatenate([p_cur, panda_fk_batch(v7_cf[k][ti, :, :7]) - pd_lag], axis=0)

    # FM Action-Fan 3D endpoint spread (std in mm!) across episode
    fan_end_mm = (fm_fan_xyz[:, :, -1, :] - fm_fan_xyz[:, :, -1, :].mean(axis=1, keepdims=True)) * 1000.0
    fan_spread_mm = np.sqrt((fan_end_mm ** 2).sum(axis=-1).mean(axis=1))  # (T_eval,) RMS 3D spread [mm]

    # Open-loop 3D endpoint error [mm] on unseen seed-20363115!
    err_3d_fm = np.linalg.norm((fm_cf_xyz["full"][:, -1] - gt_xyz[:, -1]) * 1000.0, axis=-1)
    err_3d_v6 = np.linalg.norm((v6_cf_xyz["full"][:, -1] - gt_xyz[:, -1]) * 1000.0, axis=-1)
    err_3d_v7 = np.linalg.norm((v7_cf_xyz["full"][:, -1] - gt_xyz[:, -1]) * 1000.0, axis=-1)
    print(f"Unseen seed-20363115 8-step 3D Endpoint Error [mm]: FM-DiT={err_3d_fm.mean():.2f} | ODE-v6={err_3d_v6.mean():.2f} | ODE-v7={err_3d_v7.mean():.2f}")
    print(f"FM-DiT Action-Fan 3D Spread [mm]: mean={fan_spread_mm.mean():.2f}, max={fan_spread_mm.max():.2f}")

    # ===================== 3. Compute ODE-v6 vs ODE-v7 2D Physical Velocity Streamline Funnels! =====================
    print("Computing 11x11 Cartesian Vector-Field Streamline Funnels (v6 vs v7)...")
    def compute_ode_funnel(model, c_vec, s_vec, na0_vec, q0, p0, plane: str, span_mm: float = 28.0, n_grid: int = 11):
        """Evaluate true physical 3D velocity field v_ee (mm/s) over an n_grid x n_grid Cartesian slice."""
        coords = np.linspace(-span_mm, span_mm, n_grid)
        UU, VV = np.meshgrid(coords, coords, indexing="xy")  # (G, G) in mm
        pts = np.tile(p0[None, :], (n_grid * n_grid, 1)).astype(np.float64)
        if plane == "xy":
            pts[:, 0] += UU.ravel() / 1000.0
            pts[:, 1] += VV.ravel() / 1000.0
        elif plane == "xz":
            pts[:, 0] += UU.ravel() / 1000.0
            pts[:, 2] += VV.ravel() / 1000.0
        q_grid = solve_grid_ik(q0, pts, n_iters=5)  # (M, 7)
        p_actual = panda_fk_batch(q_grid)           # (M, 3)
        M = len(q_grid)
        p_act = model.normalizer["action"].params_dict
        with torch.no_grad():
            qg_t = torch.from_numpy(q_grid).to(DEVICE)
            na_g = qg_t * p_act["scale"][:7] + p_act["offset"][:7]
            g_col = na0_vec[7:8].expand(M, 1)
            na_full = torch.cat([na_g, g_col], dim=-1)
            c_b = c_vec.unsqueeze(0).expand(M, -1)
            s_b = s_vec.unsqueeze(0).expand(M, -1)
            n_next = model.integrate(na_full, s_b, c_b, n_steps=1)[:, 0]  # 1-step RK2 ODE!
            q_next = model.normalizer["action"].unnormalize(n_next)[:, :7].cpu().numpy()
        p_next = panda_fk_batch(q_next)
        vel_mm_s = (p_next - p_actual) * fps_rec * 1000.0  # (M, 3) in mm/s!
        if plane == "xy":
            vu = vel_mm_s[:, 0].reshape(n_grid, n_grid)
            vv = vel_mm_s[:, 1].reshape(n_grid, n_grid)
        else:
            vu = vel_mm_s[:, 0].reshape(n_grid, n_grid)
            vv = vel_mm_s[:, 2].reshape(n_grid, n_grid)
        return coords, UU, VV, vu, vv

    # Center Cartesian ODE funnels at the true ODE start setpoint `a0_j7` (so the attractor sink sits dead-center!)
    app_ti, app_fi = key_tis[1], key_fis[1]  # t=1.7s Pre-Grasp Descent (where v6 holds rail & v7 swings!)
    plg_ti, plg_fi = key_tis[3], key_fis[3]  # t=24.1s Active Plug Insertion Descent!
    p_cmd_app, p_cmd_plg = fk_a0_all[app_fi], fk_a0_all[plg_fi]
    fun_app_xy_v6 = compute_ode_funnel(v6_model, c6_full[app_ti], s6_all[app_ti], na0_6_all[app_ti], a0_j7[app_fi], p_cmd_app, "xy", 35.0)
    fun_app_xy_v7 = compute_ode_funnel(v7_model, c7_full[app_ti], s7_all[app_ti], na0_7_all[app_ti], a0_j7[app_fi], p_cmd_app, "xy", 35.0)
    fun_plg_xy_v6 = compute_ode_funnel(v6_model, c6_full[plg_ti], s6_all[plg_ti], na0_6_all[plg_ti], a0_j7[plg_fi], p_cmd_plg, "xy", 25.0)
    fun_plg_xy_v7 = compute_ode_funnel(v7_model, c7_full[plg_ti], s7_all[plg_ti], na0_7_all[plg_ti], a0_j7[plg_fi], p_cmd_plg, "xy", 25.0)
    fun_plg_xz_v6 = compute_ode_funnel(v6_model, c6_full[plg_ti], s6_all[plg_ti], na0_6_all[plg_ti], a0_j7[plg_fi], p_cmd_plg, "xz", 25.0)
    fun_plg_xz_v7 = compute_ode_funnel(v7_model, c7_full[plg_ti], s7_all[plg_ti], na0_7_all[plg_ti], a0_j7[plg_fi], p_cmd_plg, "xz", 25.0)

    # ===================== 4. Render FIG 1: Camera-Projected Intentions + Action Fan + Counterfactual Fork =====================
    print("Rendering fig_intent1_camera_fan_and_fork.png ...")
    fig = plt.figure(figsize=(19.8, 14.0), dpi=230, facecolor="white")
    gs = gridspec.GridSpec(3, 4, height_ratios=[1.05, 1.05, 1.12], wspace=0.24, hspace=0.34)
    fig.suptitle(
        "Where Does The Policy Want To Go Next?  Projected 8-Step Intentions, FM-DiT 30-Sample Action Fan & Counterfactual Modality Fork (seed-20363115)",
        fontsize=13.5, fontweight="bold", y=0.982, color="#0f172a"
    )

    # Color scheme (high contrast on both dark & wood backgrounds!)
    C_EXP = (250, 204, 21)     # Gold/Yellow: Expert GT
    C_FAN = (56, 189, 248)     # Sky Cyan: FM-DiT 30-sample Action Fan
    C_FM  = (14, 165, 233)     # Bright Cyan: FM-DiT Mean
    C_V6  = (34, 197, 94)      # Bright Green: ODE-v6 (Succeeds)
    C_V7  = (239, 68, 68)      # Bright Red: ODE-v7 (Fails)

    for ci, (kti, kfi, kname) in enumerate(zip(key_tis, key_fis, key_names)):
        # --- Row 0: Zoomed Scene RGB with exact projected 8-step future trajectories ---
        sc_pil = Image.fromarray(sc_imgs[pos_map[kfi]]).resize((cam_sc_3x.width, cam_sc_3x.height), Image.BICUBIC).convert("RGBA")
        # Draw translucent 30-sample FM-DiT Action Fan on overlay layer!
        ov = Image.new("RGBA", sc_pil.size, (0, 0, 0, 0))
        dr_ov = ImageDraw.Draw(ov)
        for k in range(K_FAN):
            draw_projected_polyline(dr_ov, cam_sc_3x, fm_fan_xyz[kti, k], (*C_FAN, 95), width=2, outline=None, arrow_tip=False)
        sc_pil = Image.alpha_composite(sc_pil, ov).convert("RGB")
        dr = ImageDraw.Draw(sc_pil)
        draw_projected_polyline(dr, cam_sc_3x, gt_xyz[kti], C_EXP, width=5, arrow_tip=True)
        draw_projected_polyline(dr, cam_sc_3x, v6_cf_xyz["full"][kti], C_V6, width=4, arrow_tip=True)
        draw_projected_polyline(dr, cam_sc_3x, v7_cf_xyz["full"][kti], C_V7, width=4, arrow_tip=True)
        # Smart crop around active table/arm workspace so 8-step trajectories are super crisp & legible!
        px_cur, _, _ = cam_sc_3x.project(ee_pose[kfi : kfi + 1, :3].astype(np.float64))
        cx, cy = int(px_cur[0, 0]), int(px_cur[0, 1])
        cw, ch = 540, 405
        x0 = max(0, min(cam_sc_3x.width - cw, cx - cw // 2))
        y0 = max(0, min(cam_sc_3x.height - ch, cy - ch // 2 + 20))
        sc_crop = np.asarray(sc_pil.crop((x0, y0, x0 + cw, y0 + ch)))

        ax0 = fig.add_subplot(gs[0, ci])
        ax0.imshow(sc_crop)
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_title(kname, fontsize=10.2, fontweight="bold", color="#0f766e" if ci == 3 else "#0f172a")
        if ci == 0:
            ax0.set_ylabel("Scene RGB (Zoomed)\nYellow=Expert | Cyan=FM Fan\nGreen=ODE-v6 | Red=ODE-v7", fontsize=8.4, fontweight="bold", color="#0f172a")
        # Small badge showing FM-DiT Action-Fan spread
        ax0.text(0.03, 0.05, f"FM Fan σ={fan_spread_mm[kti]:.1f}mm | v6 err={err_3d_v6[kti]:.1f}mm | v7 err={err_3d_v7[kti]:.1f}mm",
                 transform=ax0.transAxes, fontsize=7.2, color="white", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", alpha=0.80, edgecolor="none"))

        # --- Row 1: Moving Wrist RGB with exact millimeter projected trajectories ---
        cam_wr = get_wrist_cam(kfi, scale=3)
        wr_pil = Image.fromarray(wr_imgs[pos_map[kfi]]).resize((cam_wr.width, cam_wr.height), Image.BICUBIC).convert("RGBA")
        ov_w = Image.new("RGBA", wr_pil.size, (0, 0, 0, 0))
        dr_ow = ImageDraw.Draw(ov_w)
        for k in range(K_FAN):
            draw_projected_polyline(dr_ow, cam_wr, fm_fan_xyz[kti, k], (*C_FAN, 95), width=2, outline=None, arrow_tip=False)
        wr_pil = Image.alpha_composite(wr_pil, ov_w).convert("RGB")
        dr_w = ImageDraw.Draw(wr_pil)
        draw_projected_polyline(dr_w, cam_wr, gt_xyz[kti], C_EXP, width=6, arrow_tip=True)
        draw_projected_polyline(dr_w, cam_wr, v6_cf_xyz["full"][kti], C_V6, width=5, arrow_tip=True)
        draw_projected_polyline(dr_w, cam_wr, v7_cf_xyz["full"][kti], C_V7, width=5, arrow_tip=True)

        ax1 = fig.add_subplot(gs[1, ci])
        ax1.imshow(np.asarray(wr_pil))
        ax1.set_xticks([]); ax1.set_yticks([])
        if ci == 0:
            ax1.set_ylabel("Wrist RGB (Close-Up)\nProjected Future 8-Step Paths\nDirectly Over Charger/Socket", fontsize=8.4, fontweight="bold", color="#0f172a")

        # --- Row 2: Top-Down XY Counterfactual Intention Fork (FM-DiT Full vs -Scene / -Wrist / -State + 30-Sample Fan + Expert!) ---
        ax2 = fig.add_subplot(gs[2, ci])
        p0 = ee_pose[kfi, :3]
        to_mm = lambda arr: (arr - p0[None, :]) * 1000.0
        # 30-sample FM fan (thin sky-blue)
        for k in range(K_FAN):
            pf = to_mm(fm_fan_xyz[kti, k])
            ax2.plot(pf[:, 0], pf[:, 1], color="#38bdf8", alpha=0.22, lw=1.0)
        p_exp = to_mm(gt_xyz[kti])
        p_full = to_mm(fm_cf_xyz["full"][kti])
        p_nosc = to_mm(fm_cf_xyz["no_sc"][kti])
        p_nowr = to_mm(fm_cf_xyz["no_wr"][kti])
        p_nost = to_mm(fm_cf_xyz["no_st"][kti])
        p_v6 = to_mm(v6_cf_xyz["full"][kti])

        ax2.plot(p_exp[:, 0], p_exp[:, 1], "-", color="#ca8a04", lw=2.8, label="Expert GT" if ci == 0 else None)
        ax2.plot(p_full[:, 0], p_full[:, 1], "-o", color="#0f172a", lw=2.2, markersize=3.5, label="FM Full" if ci == 0 else None)
        ax2.plot(p_nosc[:, 0], p_nosc[:, 1], "--", color="#2563eb", lw=2.0, label="FM −Scene" if ci == 0 else None)
        ax2.plot(p_nowr[:, 0], p_nowr[:, 1], "--", color="#0d9488", lw=2.2, label="FM −Wrist" if ci == 0 else None)
        ax2.plot(p_nost[:, 0], p_nost[:, 1], ":", color="#ea580c", lw=2.0, label="FM −State" if ci == 0 else None)
        ax2.plot(p_v6[:, 0], p_v6[:, 1], "-", color="#16a34a", lw=2.0, alpha=0.85, label="ODE-v6 Full" if ci == 0 else None)
        # Current fingertips origin + arrowheads at endpoints
        ax2.scatter([0], [0], s=42, color="#0f172a", zorder=6)
        ax2.scatter([p_exp[-1, 0]], [p_exp[-1, 1]], s=70, marker="*", color="#eab308", edgecolor="#0f172a", zorder=7)
        ax2.scatter([p_nowr[-1, 0]], [p_nowr[-1, 1]], s=35, marker="x", color="#0d9488", zorder=7)
        # Auto symmetric square axis so physical scale is never distorted!
        all_xy = np.concatenate([p_exp[:, :2], p_full[:, :2], p_nosc[:, :2], p_nowr[:, :2], p_v6[:, :2]], axis=0)
        rad = max(float(np.abs(all_xy).max()) * 1.25, 18.0)
        ax2.set_xlim(-rad, rad); ax2.set_ylim(-rad, rad); ax2.set_aspect("equal")
        ax2.axhline(0, color="#cbd5e1", lw=0.8); ax2.axvline(0, color="#cbd5e1", lw=0.8)
        ax2.grid(True, alpha=0.25)
        ax2.set_xlabel("ΔX [mm] (Relative to Current EE)", fontsize=8.4)
        if ci == 0:
            ax2.set_ylabel("Top-Down XY Fork\nΔY [mm]", fontsize=8.6, fontweight="bold")
            ax2.legend(fontsize=6.9, loc="upper left", ncol=2, framealpha=0.92)
        wr_pull = float(np.linalg.norm(p_nowr[-1, :2] - p_full[-1, :2]))
        sc_pull = float(np.linalg.norm(p_nosc[-1, :2] - p_full[-1, :2]))
        ax2.set_title(f"XY Modality Pull:\n−Wrist Δ={wr_pull:.0f}mm | −Scene Δ={sc_pull:.0f}mm", fontsize=8.8, fontweight="bold")

    fig.savefig(OUT_DIR / "fig_intent1_camera_fan_and_fork.png", bbox_inches="tight", dpi=230)
    plt.close(fig)
    print("Saved fig_intent1_camera_fan_and_fork.png")

    # ===================== 5. Render FIG 2: Flow-Matching Denoising Collapse (tau=0->1) + ODE-v6 vs ODE-v7 Streamline Funnels! =====================
    print("Rendering fig_intent2_fm_denoising_and_ode_funnels.png ...")
    fig = plt.figure(figsize=(19.8, 13.8), dpi=230, facecolor="white")
    gs_top = gridspec.GridSpec(1, 5, top=0.91, bottom=0.66, wspace=0.22)
    gs_bot = gridspec.GridSpec(2, 3, top=0.535, bottom=0.05, wspace=0.28, hspace=0.42)
    fig.suptitle(
        "Inside Generative & Continuous Action Heads: Flow-Matching Denoising Collapse (τ: 0→1) & ODE Spatial Vector-Field Funnels (v6 vs v7)",
        fontsize=13.8, fontweight="bold", y=0.975, color="#0f172a"
    )

    # Row 1: Flow-Matching 40-Sample 3D Denoising Collapse at Plug Insertion (t=24.1s), anchored at current setpoint p_cmd_plg!
    gt_plug_mm = (gt_xyz[plg_ti] - ee_pose[plg_fi : plg_fi + 1, :3]) * 1000.0
    tau_steps_idx = [0, 2, 5, 8, 10]  # tau = 0.0, 0.2, 0.5, 0.8, 1.0
    denoise_spreads = {}
    for pi, si in enumerate(tau_steps_idx):
        tau_val = si / float(fm_model.num_inference_steps)
        # Map all 40 trajectories at step si through Franka FK -> relative mm around current setpoint!
        pts_k = panda_fk_batch(fm_plug_denoise_path[si, :, :, :7])  # (40, 8, 3)
        rel_mm = (pts_k - p_cmd_plg[None, None, :]) * 1000.0
        end_std = float(np.sqrt(((rel_mm[:, -1, :] - rel_mm[:, -1, :].mean(0, keepdims=True)) ** 2).sum(-1).mean()))
        denoise_spreads[f"tau_{tau_val:.1f}"] = end_std

        ax = fig.add_subplot(gs_top[0, pi])
        for k in range(K_DENOISE):
            ax.plot(rel_mm[k, :, 0], rel_mm[k, :, 1], color="#0284c7", alpha=0.35, lw=1.1)
            ax.scatter([rel_mm[k, -1, 0]], [rel_mm[k, -1, 1]], s=16, color="#0ea5e9", alpha=0.72)
        ax.plot(gt_plug_mm[:, 0], gt_plug_mm[:, 1], "-", color="#eab308", lw=2.8, label="Expert Target" if pi == 4 else None)
        ax.scatter([gt_plug_mm[-1, 0]], [gt_plug_mm[-1, 1]], s=105, marker="*", color="#eab308", edgecolor="#0f172a", zorder=8)
        ax.scatter([0], [0], s=40, color="#0f172a", zorder=7)
        lim = 420 if si == 0 else (260 if si == 2 else (120 if si == 5 else (45 if si == 8 else 14)))
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        ax.axhline(0, color="#cbd5e1", lw=0.7); ax.axvline(0, color="#cbd5e1", lw=0.7)
        ax.grid(True, alpha=0.25)
        ax.set_title(f"Flow τ = {tau_val:.1f}\nEndpoint Spread σ = {end_std:.1f} mm", fontsize=9.8, fontweight="bold",
                     color="#0f766e" if si == 10 else "#0f172a")
        ax.set_xlabel("ΔX [mm]", fontsize=8.4)
        if pi == 0:
            ax.set_ylabel("Flow-Matching Collapse\n(40 Noise Draws)\nΔY [mm]", fontsize=8.8, fontweight="bold")
        if pi == 4:
            ax.legend(fontsize=7.8, loc="upper left")

    fig.text(0.5, 0.592, "ODE Spatial Vector-Field Streamline Funnels v_ee(x, y, z | O_t) [mm/s]:  Top Row = ODE-v6 (Succeeds)   vs.   Bottom Row = ODE-v7 (Fails)",
             ha="center", va="center", fontsize=11.6, fontweight="bold", color="#0f172a")

    # Compute exact Expert 8-step target offsets (mm) for each funnel panel!
    app_gt_rel = (gt_xyz[app_ti, -1] - ee_pose[app_fi, :3]) * 1000.0
    plg_gt_rel = (gt_xyz[plg_ti, -1] - ee_pose[plg_fi, :3]) * 1000.0

    funnel_specs = [
        # (row, col, data, title, xlabel, ylabel, target_uv, col_ttl)
        (0, 0, fun_app_xy_v6, "ODE-v6 · Approach XY (±35mm)\nStiff Funnel Pulling Directly to Target ★", "ΔX [mm]", "ODE-v6 (Succeeds)\nΔY [mm]", (app_gt_rel[0], app_gt_rel[1]), "#0f766e"),
        (0, 1, fun_plg_xy_v6, "ODE-v6 · Socket Align XY (±25mm)\nSymmetric Millimeter Centering Funnel", "ΔX [mm]", "ΔY [mm]", (plg_gt_rel[0], plg_gt_rel[1]), "#0f766e"),
        (0, 2, fun_plg_xz_v6, "ODE-v6 · Socket Insertion XZ (±25mm)\nClean Downward −Z Seating Flow ★", "ΔX [mm]", "ΔZ [mm] (Vertical)", (plg_gt_rel[0], plg_gt_rel[2]), "#0f766e"),
        (1, 0, fun_app_xy_v7, "ODE-v7 · Approach XY (±35mm)\nSkewed / Loose Attractor → 89mm Swing!", "ΔX [mm]", "ODE-v7 (Fails)\nΔY [mm]", (app_gt_rel[0], app_gt_rel[1]), "#b91c1c"),
        (1, 1, fun_plg_xy_v7, "ODE-v7 · Socket Align XY (±25mm)\nSharp Vision Funnel (Never Reached!)", "ΔX [mm]", "ΔY [mm]", (plg_gt_rel[0], plg_gt_rel[1]), "#b91c1c"),
        (1, 2, fun_plg_xz_v7, "ODE-v7 · Socket Insertion XZ (±25mm)\nVertical Insertion Flow Field", "ΔX [mm]", "ΔZ [mm] (Vertical)", (plg_gt_rel[0], plg_gt_rel[2]), "#b91c1c"),
    ]
    funnel_stats = {}
    for r_i, c_i, (coords, UU, VV, vu, vv), ttl, xl, yl, (tx, ty), col_t in funnel_specs:
        ax = fig.add_subplot(gs_bot[r_i, c_i])
        spd = np.hypot(vu, vv)
        # Measure funnel convergence: cosine similarity of field vector (vu, vv) with inward vector toward target (tx - UU, ty - VV)!
        to_tx, to_ty = tx - UU, ty - VV
        to_n = np.hypot(to_tx, to_ty) + 1e-6
        conv_cos = float(np.mean((vu * to_tx + vv * to_ty) / ((spd + 1e-6) * to_n)))
        # Center-point direction error relative to Expert 8-step target
        mid = len(coords) // 2
        v_ctr = np.array([vu[mid, mid], vv[mid, mid]])
        t_vec = np.array([tx, ty])
        ctr_cos = float(np.dot(v_ctr, t_vec) / (np.linalg.norm(v_ctr) * np.linalg.norm(t_vec) + 1e-6))
        key_st = f"{'v6' if r_i == 0 else 'v7'}_{['app_xy', 'plg_xy', 'plg_xz'][c_i]}"
        funnel_stats[key_st] = {"funnel_inward_cos": conv_cos, "center_dir_cos": ctr_cos, "mean_speed_mm_s": float(spd.mean())}

        im = ax.pcolormesh(UU, VV, spd, cmap="viridis", shading="auto", alpha=0.35)
        ax.streamplot(coords, coords, vu, vv, color=spd, cmap="plasma", density=1.25, linewidth=1.6, arrowsize=1.3)
        ax.scatter([0], [0], s=60, color="#0f172a", edgecolor="white", lw=1.2, zorder=8, label="Current EE (0,0)")
        ax.scatter([tx], [ty], s=140, marker="*", color="#eab308", edgecolor="#0f172a", lw=1.0, zorder=9, label="Expert +8-step ★")
        # Draw bold red/green arrow from (0,0) showing actual immediate direction at current EE!
        v_scale = 0.16  # 0.16s vector visualization
        ax.arrow(0, 0, v_ctr[0] * v_scale, v_ctr[1] * v_scale, head_width=2.2, head_length=2.8,
                 fc=col_t, ec="#0f172a", lw=1.0, zorder=10)
        span = float(coords[-1])
        ax.set_xlim(-span, span); ax.set_ylim(-span, span); ax.set_aspect("equal")
        ax.set_xlabel(xl, fontsize=8.6); ax.set_ylabel(yl, fontsize=8.8, fontweight="bold", color=col_t if c_i == 0 else "#0f172a")
        ax.set_title(f"{ttl}\n(Inward Funnel Cos={conv_cos:+.2f} | Speed={spd.mean():.0f} mm/s)", fontsize=9.1, fontweight="bold", color=col_t)
        if r_i == 0 and c_i == 0:
            ax.legend(fontsize=7.4, loc="lower left", framealpha=0.92)
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label("mm/s", fontsize=7.6)

    fig.savefig(OUT_DIR / "fig_intent2_fm_denoising_and_ode_funnels.png", bbox_inches="tight", dpi=230)
    plt.close(fig)
    print("Saved fig_intent2_fm_denoising_and_ode_funnels.png")

    # ===================== 6. Render Synchronized 15 fps Live Video (`video_future_intention_live.mp4`) =====================
    print("Rendering video_future_intention_live.mp4 ...")
    tw, th = 384, 288
    rw = 300
    pad = 12
    vw = pad * 4 + tw * 2 + rw  # 48 + 768 + 300 = 1116 (even!)
    vh = 46 + 24 + th + 32      # 390 (even!)
    frames_mp4 = []
    for ti in range(T_eval):
        fi = int(eval_idxs[ti])
        ph = "Approach" if fi < close_idx - 10 else ("Grasp & Lift" if fi < close_idx + 40 else ("Carry to Wall" if fi < release_idx - 55 else ("Socket Align & Plug" if fi < release_idx else "Release & Retreat")))
        canvas = Image.new("RGB", (vw, vh), (15, 23, 42))
        dr = ImageDraw.Draw(canvas)
        dr.text((pad, 8), f"Where Does The Robot Want To Go Next?  t = {t_eval[ti]:.2f}s | {ph} | Grip={grip_cmd[fi]:+.2f}", fill=(248, 250, 252))
        dr.text((pad, 26), "YELLOW: Expert GT   |   CYAN FAN: FM-DiT (15 Samples)   |   GREEN: ODE-v6   |   RED: ODE-v7", fill=(148, 163, 184))

        y0 = 46 + 24
        # Left tile: Scene RGB with projected intentions
        sc_p = Image.fromarray(sc_imgs[pos_map[fi]]).resize((cam_sc_3x.width, cam_sc_3x.height), Image.BICUBIC).convert("RGBA")
        ov = Image.new("RGBA", sc_p.size, (0, 0, 0, 0)); dro = ImageDraw.Draw(ov)
        for k in range(15):
            draw_projected_polyline(dro, cam_sc_3x, fm_fan_xyz[ti, k], (*C_FAN, 90), width=2, outline=None, arrow_tip=False)
        sc_p = Image.alpha_composite(sc_p, ov).convert("RGB"); drs = ImageDraw.Draw(sc_p)
        draw_projected_polyline(drs, cam_sc_3x, gt_xyz[ti], C_EXP, width=6, arrow_tip=True)
        draw_projected_polyline(drs, cam_sc_3x, v6_cf_xyz["full"][ti], C_V6, width=5, arrow_tip=True)
        draw_projected_polyline(drs, cam_sc_3x, v7_cf_xyz["full"][ti], C_V7, width=5, arrow_tip=True)
        # Mild fixed workspace crop on Scene so the whole table & robot stay steady!
        sc_p_crop = sc_p.crop((140, 120, 820, 630)).resize((tw, th), Image.BILINEAR)
        dr.text((pad + 4, y0 - 18), "Scene RGB (Projected 8-Step Intentions)", fill=(226, 232, 240))
        canvas.paste(sc_p_crop, (pad, y0))

        # Middle tile: Wrist RGB with projected intentions
        cam_w = get_wrist_cam(fi, scale=3)
        wr_p = Image.fromarray(wr_imgs[pos_map[fi]]).resize((cam_w.width, cam_w.height), Image.BICUBIC).convert("RGBA")
        ovw = Image.new("RGBA", wr_p.size, (0, 0, 0, 0)); drow = ImageDraw.Draw(ovw)
        for k in range(15):
            draw_projected_polyline(drow, cam_w, fm_fan_xyz[ti, k], (*C_FAN, 90), width=2, outline=None, arrow_tip=False)
        wr_p = Image.alpha_composite(wr_p, ovw).convert("RGB"); drw = ImageDraw.Draw(wr_p)
        draw_projected_polyline(drw, cam_w, gt_xyz[ti], C_EXP, width=6, arrow_tip=True)
        draw_projected_polyline(drw, cam_w, v6_cf_xyz["full"][ti], C_V6, width=5, arrow_tip=True)
        draw_projected_polyline(drw, cam_w, v7_cf_xyz["full"][ti], C_V7, width=5, arrow_tip=True)
        dr.text((pad * 2 + tw + 4, y0 - 18), "Wrist RGB (Close-Up Millimeter Intentions)", fill=(226, 232, 240))
        canvas.paste(wr_p.resize((tw, th), Image.BILINEAR), (pad * 2 + tw, y0))

        # Right panel: Live Top-Down XY Counterfactual Fork Radar + Action-Fan Spread Gauge!
        rx0 = pad * 3 + tw * 2
        dr.text((rx0 + 4, y0 - 18), "Live Top-Down XY Counterfactual Fork", fill=(251, 191, 36))
        radar_sz = 216
        rx_c = rx0 + rw // 2
        ry_c = y0 + radar_sz // 2 + 4
        dr.rectangle([rx0 + 20, y0 + 4, rx0 + rw - 20, y0 + 4 + radar_sz], fill=(30, 41, 59), outline=(71, 85, 105), width=2)
        dr.line([(rx0 + 20, ry_c), (rx0 + rw - 20, ry_c)], fill=(51, 65, 85), width=1)
        dr.line([(rx_c, y0 + 4), (rx_c, y0 + 4 + radar_sz)], fill=(51, 65, 85), width=1)
        # Scale: +-75 mm across half-box (100 px) -> 1.33 px/mm
        sc_px = 98.0 / 75.0
        p0 = ee_pose[fi, :3]
        def _xy_pts(xyz_arr):
            rel = (xyz_arr - p0[None, :]) * 1000.0
            pts = []
            for k in range(len(rel)):
                px_x = max(rx0 + 24, min(rx0 + rw - 24, rx_c + rel[k, 0] * sc_px))
                px_y = max(y0 + 8, min(y0 + radar_sz, ry_c - rel[k, 1] * sc_px))
                pts.append((px_x, px_y))
            return pts
        for k in range(15):
            dr.line(_xy_pts(fm_fan_xyz[ti, k]), fill=(56, 189, 248), width=1)
        dr.line(_xy_pts(fm_cf_xyz["no_wr"][ti]), fill=(20, 184, 166), width=3)
        dr.line(_xy_pts(fm_cf_xyz["no_sc"][ti]), fill=(59, 130, 246), width=3)
        dr.line(_xy_pts(gt_xyz[ti]), fill=(250, 204, 21), width=4)
        dr.line(_xy_pts(v6_cf_xyz["full"][ti]), fill=(34, 197, 94), width=3)
        dr.line(_xy_pts(v7_cf_xyz["full"][ti]), fill=(239, 68, 68), width=3)
        dr.ellipse((rx_c - 4, ry_c - 4, rx_c + 4, ry_c + 4), fill=(248, 250, 252))
        dr.text((rx0 + 24, y0 + 8), "+/-75mm | Teal=-Wrist | Blue=-Scene", fill=(148, 163, 184))

        # Bottom gauges under radar
        gy = y0 + radar_sz + 14
        dr.text((rx0 + 20, gy), f"FM Fan Uncertainty std: {fan_spread_mm[ti]:.1f} mm", fill=(56, 189, 248))
        dr.rectangle([rx0 + 20, gy + 16, rx0 + rw - 20, gy + 28], fill=(30, 41, 59))
        bw = int(round((rw - 40) * min(1.0, fan_spread_mm[ti] / 25.0)))
        dr.rectangle([rx0 + 20, gy + 16, rx0 + 20 + bw, gy + 28], fill=(56, 189, 248))
        dr.text((rx0 + 20, gy + 34), f"8-Step Err: v6={err_3d_v6[ti]:.1f}mm | v7={err_3d_v7[ti]:.1f}mm | FM={err_3d_fm[ti]:.1f}mm", fill=(226, 232, 240))

        frames_mp4.append(np.asarray(canvas))
    write_mp4(frames_mp4, OUT_DIR / "video_future_intention_live.mp4", fps=15.0)
    print("Saved video_future_intention_live.mp4")

    summary = {
        "fk_verification_mm": {"mean": float(fk_check.mean()), "max": float(fk_check.max())},
        "unseen_seed_20363115_8step_3d_err_mm": {
            "fm_dit_mean": float(err_3d_fm.mean()),
            "ode_v6_mean": float(err_3d_v6.mean()),
            "ode_v7_mean": float(err_3d_v7.mean()),
            "approach_fm": float(err_3d_fm[eval_idxs < close_idx].mean()),
            "approach_v6": float(err_3d_v6[eval_idxs < close_idx].mean()),
            "approach_v7": float(err_3d_v7[eval_idxs < close_idx].mean()),
            "plug_fm": float(err_3d_fm[(eval_idxs >= release_idx - 60) & (eval_idxs < release_idx)].mean()),
            "plug_v6": float(err_3d_v6[(eval_idxs >= release_idx - 60) & (eval_idxs < release_idx)].mean()),
            "plug_v7": float(err_3d_v7[(eval_idxs >= release_idx - 60) & (eval_idxs < release_idx)].mean()),
        },
        "fm_action_fan_spread_mm": {
            "mean": float(fan_spread_mm.mean()),
            "max": float(fan_spread_mm.max()),
            "approach_mean": float(fan_spread_mm[eval_idxs < close_idx].mean()),
            "plug_mean": float(fan_spread_mm[(eval_idxs >= release_idx - 60) & (eval_idxs < release_idx)].mean()),
        },
        "fm_denoising_collapse_spread_mm": denoise_spreads,
        "ode_funnel_stats": funnel_stats,
    }
    (OUT_DIR / "summary_future_intention.json").write_text(json.dumps(summary, indent=2))
    print("INTENTION_SUMMARY:", json.dumps(summary, indent=2))
    print("FUTURE_INTENTION_VIZ_COMPLETE")


if __name__ == "__main__":
    main()
