"""Flow-Matching Velocity-Field Attribution Prototype on Real Trained Checkpoints.

Analyzes TWO existing trained checkpoints on OSL-ChargerSocket-Warp-v0 (episode_0000):
  1) `runs/<task>/<fm-run>/policy.pt` — Rectified FlowMatchingDiTImagePolicy
     (10-step Midpoint ODE on tau in [0, 1], Scene + Wrist SigLIP2 4x4 + 16D State)
     -> Exact 3-Stream Shapley Velocity Attribution across (task time t, flow time tau)
     -> Coarse-to-Fine Denoising Schedule along tau in [0, 1]
     -> 3 Streams x 3 Action DoF Groups Division-of-Labor Matrix
     -> Counterfactual ODE Trajectory Divergence (Full vs -Scene / -Wrist / -State)
     -> Backpropagated 14x14 Spatial Velocity Gradient Saliency at tau=0.1 vs tau=0.9
  2) `runs/<task>/<ode-run>/policy.pt` — Continuous ODEImagePolicy
     (End-to-End Unfrozen DINOv3 + 28x38 HighResGeoStem + 64 SpatialSoftmax Keypoints)
     -> High-Res 28x38 Spatial Velocity Gradient Saliency on the exact same Scene & Wrist frames!
"""
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/root/gpufree-data/dzh/models/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "runs/charger-action-heads/fm/ODE-POLICY-992bf3be9af744eaa36c5c2bac6cba4450d1586a"))

from policy.charger_action_heads import make_policy
from policy.images import image_tensor
from policy.umi_vision import FrozenSpatialVision

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H5_PATH = REPO_ROOT / "runs/charger-experts-60/dataset/franka_panda.h5"
FM_CKPT = REPO_ROOT / "runs/charger-action-heads/fm/policy.pt"
V7_CKPT = REPO_ROOT / "runs/charger-action-heads/dinov3-ode-v7/policy.pt"
OUT_DIR = REPO_ROOT / "outputs/fm_velocity_attribution"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def overlay_heatmap(rgb_u8: np.ndarray, heat_hw: np.ndarray, alpha: float = 0.55, cmap_name: str = "jet", crop_box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    H, W = rgb_u8.shape[:2]
    hm = heat_hw.astype(np.float32)
    lo, hi = np.percentile(hm, 10), np.percentile(hm, 99.2)
    hm01 = np.clip((hm - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    if crop_box is None:
        hm_up = F.interpolate(torch.from_numpy(hm01)[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0].numpy()
    else:
        y0, y1, x0, x1 = crop_box
        hm_up = np.zeros((H, W), dtype=np.float32)
        hm_up[y0:y1, x0:x1] = F.interpolate(
            torch.from_numpy(hm01)[None, None], size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False
        )[0, 0].numpy()
    cm = matplotlib.colormaps[cmap_name](hm_up)[..., :3] * 255.0
    # Modulate alpha by heat intensity so low-saliency background stays clean & readable!
    a = (alpha * (0.20 + 0.80 * hm_up))[..., None]
    out = rgb_u8.astype(np.float32) * (1.0 - a) + cm * a
    return np.clip(out, 0, 255).round().astype(np.uint8)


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
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with rc={rc}")


def exact_shapley_3(vals_dict: dict[tuple[int, int, int], np.ndarray]) -> np.ndarray:
    """Exact Shapley value for 3 streams (0=Scene, 1=Wrist, 2=State) given v(subset) for all 8 binary tuples.
    Returns array of shape (3, *val_shape).
    """
    # Weights for |S| in {0, 1, 2} with N=3: |S|!(N-|S|-1)!/N! -> |S|=0: 1/3, |S|=1: 1/6, |S|=2: 1/3
    w_map = {0: 1.0 / 3.0, 1: 1.0 / 6.0, 2: 1.0 / 3.0}
    sample_v = next(iter(vals_dict.values()))
    out = np.zeros((3, *sample_v.shape), dtype=np.float64)
    for i in range(3):
        for b0 in (0, 1):
            for b1 in (0, 1):
                for b2 in (0, 1):
                    bits = [b0, b1, b2]
                    if bits[i] == 1:
                        continue
                    s_sz = sum(bits)
                    b_with = list(bits); b_with[i] = 1
                    marginal = vals_dict[tuple(b_with)] - vals_dict[tuple(bits)]
                    out[i] += w_map[s_sz] * marginal
    return out


def main():
    # 1. Load real ChargerSocket expert trajectory (episode_0000)
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_0000"]
        sc_full = ep["observation.images.scene"][:]   # (L, 240, 320, 3) uint8
        wr_full = ep["observation.images.wrist"][:]   # (L, 240, 320, 3) uint8
        st_full = ep["observation.state"][:]          # (L, 77) float32
        act_full = ep["action"][:]                    # (L, 8) float32
        ts_full = ep["timestamp"][:]                  # (L,) float64

    L = len(act_full)
    t_sec_full = ts_full - ts_full[0]
    state16_full = st_full[:, 9:25].astype(np.float32)  # exact state_columns 9..24 from charger_data.py!
    # 23D state for ODE-v7: 16D state (cols 9:25) + 7D tracking residual (prev_cmd_j7 - measured_j7), where measured_j7 is cols 0:7 (exact charger_data.py line 123!)
    measured_j7 = st_full[:, :7].astype(np.float32)
    prev_cmd_j7 = np.concatenate([measured_j7[0:1], act_full[:-1, :7]], axis=0).astype(np.float32)
    state23_full = np.concatenate([state16_full, prev_cmd_j7 - measured_j7], axis=-1).astype(np.float32)

    # Identify key physical phase timestamps directly from gripper & arm motion!
    grip_cmd = act_full[:, 7]
    close_idx = int(np.argmax(grip_cmd < 0.0)) if (grip_cmd < 0.0).any() else L // 4
    # Release is first transition back to >0 after grasp
    after_close = np.where((np.arange(L) > close_idx + 50) & (grip_cmd > 0.0))[0]
    release_idx = int(after_close[0]) if len(after_close) > 0 else int(L * 0.85)
    print(f"Loaded episode_0000: L={L} ({t_sec_full[-1]:.1f}s) | Grasp={close_idx} ({t_sec_full[close_idx]:.1f}s) | Release={release_idx} ({t_sec_full[release_idx]:.1f}s)")

    # Subsample every 6 steps (~172 frames across full 34s episode) for clean temporal curves + video
    eval_idxs = np.arange(4, L - 10, 6)
    T_eval = len(eval_idxs)
    t_eval = t_sec_full[eval_idxs]

    # ===================== 2. Load Trained Flow-Matching DiT (`fm/policy.pt`) =====================
    print("Loading trained FlowMatchingDiTImagePolicy (runs/charger-action-heads/fm/policy.pt)...")
    fm_payload = torch.load(FM_CKPT, map_location="cpu", weights_only=True)
    fm_cfg = fm_payload["config"]
    fm_model = make_policy(fm_cfg, "fm", pretrained_vision=False)
    fm_model.load_state_dict(fm_payload["model"])
    fm_model.to(DEVICE).eval()

    siglip_vis = FrozenSpatialVision(fm_cfg["vision_model"], pool_grid=4).to(DEVICE).eval()
    H_hist = int(fm_cfg["history_frames"])  # 3
    H_hor = int(fm_model.horizon)           # 10

    # Pre-extract 4x4 pooled SigLIP2 features across the episode (matching training!)
    print("Extracting SigLIP2 4x4 features for FM-DiT across episode...")
    need_frames = sorted(set(int(max(0, idx - k)) for idx in eval_idxs for k in range(H_hist)))
    idx_to_pos = {fi: pos for pos, fi in enumerate(need_frames)}
    sc_need = torch.from_numpy(sc_full[need_frames])
    wr_need = torch.from_numpy(wr_full[need_frames])

    feat_sc_list, feat_wr_list = [], []
    with torch.no_grad():
        for i in range(0, len(need_frames), 64):
            feat_sc_list.append(siglip_vis(sc_need[i:i+64].to(DEVICE)).cpu())
            feat_wr_list.append(siglip_vis(wr_need[i:i+64].to(DEVICE)).cpu())
    feat_sc_all = torch.cat(feat_sc_list, dim=0)  # (M, 12288)
    feat_wr_all = torch.cat(feat_wr_list, dim=0)  # (M, 12288)

    # Build normalized (T_eval, 3, 2, 12288) features and (T_eval, 3, 16) agent_pos windows
    win_feat = torch.zeros((T_eval, H_hist, 2, 12288), dtype=torch.float32)
    win_state = torch.zeros((T_eval, H_hist, 16), dtype=torch.float32)
    win_act_gt = torch.zeros((T_eval, H_hor, 8), dtype=torch.float32)
    for ti, fi in enumerate(eval_idxs):
        for h in range(H_hist):
            src_f = max(0, int(fi) - (H_hist - 1 - h))
            p = idx_to_pos[src_f]
            win_feat[ti, h, 0] = feat_sc_all[p]
            win_feat[ti, h, 1] = feat_wr_all[p]
            win_state[ti, h] = torch.from_numpy(state16_full[src_f])
        # Ground-truth future action chunk starting at fi - (H_hist - 1)
        s0 = max(0, int(fi) - (H_hist - 1))
        win_act_gt[ti] = torch.from_numpy(act_full[s0 : s0 + H_hor])

    # Compute projected obs tokens per stream for exact fast Shapley ablation!
    # In FeatureProjection: [proj_scene (128), proj_wrist (128), norm_state (16)] = 272 per history step -> 816 total!
    with torch.no_grad():
        n_state = fm_model.normalizer["agent_pos"].normalize(win_state.to(DEVICE))
        f_flat = win_feat.to(DEVICE).reshape(-1, 2, 12288)
        proj_sc = fm_model.obs_encoder.visual[0](f_flat[:, 0]).reshape(T_eval, H_hist, 128)
        proj_wr = fm_model.obs_encoder.visual[1](f_flat[:, 1]).reshape(T_eval, H_hist, 128)
        # Episode-mean baseline per stream (faithful counterfactual occlusion!)
        base_sc = proj_sc.mean(dim=0, keepdim=True)
        base_wr = proj_wr.mean(dim=0, keepdim=True)
        base_st = n_state.mean(dim=0, keepdim=True)
        n_act_gt = fm_model.normalizer["action"].normalize(win_act_gt.to(DEVICE))

    def make_global_cond(b_sc: int, b_wr: int, b_st: int) -> torch.Tensor:
        c_sc = proj_sc if b_sc else base_sc.expand_as(proj_sc)
        c_wr = proj_wr if b_wr else base_wr.expand_as(proj_wr)
        c_st = n_state if b_st else base_st.expand_as(n_state)
        return torch.cat([c_sc, c_wr, c_st], dim=-1).reshape(T_eval, -1)  # (T_eval, 816)

    # ===================== 3. Exact 3-Stream Shapley Velocity Attribution Across (t, tau) =====================
    print("Computing exact 3-stream Shapley velocity attribution across ALL (t, tau)...")
    taus = np.linspace(0.05, 0.95, 10).astype(np.float32)
    N_tau = len(taus)
    N_mc = 4  # Average over 4 Gaussian noise draws for low-variance flow trajectories!

    # Fix deterministic noise samples for clean paired counterfactual comparison!
    gen = torch.Generator(device=DEVICE).manual_seed(2026)
    noises = torch.randn((N_mc, T_eval, H_hor, 8), device=DEVICE, generator=gen) * fm_model.init_noise_std

    # First evaluate Full conditional velocity field v_full(a_tau, tau | O) along straight-line OT path a_tau = (1-tau)*eps + tau*a_gt
    with torch.no_grad():
        gc_full = make_global_cond(1, 1, 1)
        # Store velocity divergence ||v(S) - v(empty)|| and ||v(full) - v(S)|| for exact Shapley!
        # Use game value: F(S) = -||v(S) - v(full)||_2 (so F(full)=0, F(empty)=-||v(empty)-v(full)||; Shapley sums to ||v(full)-v(empty)||!)
        # Even cleaner & strictly positive marginal: v_gain(S) = ||v(full) - v(empty)|| - ||v(full) - v(S)||
        # Compute full velocity v_full: (N_tau, N_mc, T_eval, H_hor, 8)
        v_subsets_all = {}  # bits -> (N_tau, T_eval, 4) [Total, ArmBase J1-4, WristOrient J5-7, Gripper J8]
        v_full_cache = []
        for k_tau, tau_val in enumerate(taus):
            tau_t = torch.full((T_eval,), float(tau_val), device=DEVICE)
            v_mc = []
            for m in range(N_mc):
                a_tau = (1.0 - tau_val) * noises[m] + tau_val * n_act_gt
                v_mc.append(fm_model.model(a_tau, tau_t, global_cond=gc_full))
            v_full_cache.append(torch.stack(v_mc, dim=0))  # (N_mc, T_eval, H_hor, 8)

        # Evaluate all 8 subsets!
        err_dict = {}
        for b0 in (0, 1):
            for b1 in (0, 1):
                for b2 in (0, 1):
                    bits = (b0, b1, b2)
                    gc_s = make_global_cond(b0, b1, b2)
                    arr = np.zeros((N_tau, T_eval, 4), dtype=np.float64)
                    for k_tau, tau_val in enumerate(taus):
                        tau_t = torch.full((T_eval,), float(tau_val), device=DEVICE)
                        vf = v_full_cache[k_tau]
                        d_tot, d_base, d_wri, d_grp = [], [], [], []
                        for m in range(N_mc):
                            a_tau = (1.0 - tau_val) * noises[m] + tau_val * n_act_gt
                            vs = fm_model.model(a_tau, tau_t, global_cond=gc_s)
                            diff = (vf[m] - vs)[:, H_hist - 1 :, :]  # execute horizon (T_eval, 8, 8)
                            d_tot.append(torch.linalg.norm(diff, dim=(1, 2)))
                            d_base.append(torch.linalg.norm(diff[:, :, :4], dim=(1, 2)))
                            d_wri.append(torch.linalg.norm(diff[:, :, 4:7], dim=(1, 2)))
                            d_grp.append(torch.linalg.norm(diff[:, :, 7:8], dim=(1, 2)))
                        arr[k_tau, :, 0] = torch.stack(d_tot).mean(0).cpu().numpy()
                        arr[k_tau, :, 1] = torch.stack(d_base).mean(0).cpu().numpy()
                        arr[k_tau, :, 2] = torch.stack(d_wri).mean(0).cpu().numpy()
                        arr[k_tau, :, 3] = torch.stack(d_grp).mean(0).cpu().numpy()
                    err_dict[bits] = arr

    # Characteristic function v_char(S) = err(empty) - err(S) -> exact Shapley!
    char_dict = {bits: err_dict[(0, 0, 0)] - err_dict[bits] for bits in err_dict}
    shap = exact_shapley_3(char_dict)  # (3, N_tau, T_eval, 4)
    shap_pos = np.maximum(shap, 0.0)

    # ===================== 4. Counterfactual Full ODE Rollouts (All T_eval frames) =====================
    print("Running full 10-step Midpoint ODE counterfactual rollouts (Full vs -Scene / -Wrist / -State)...")
    def run_ode_rollout(gc_tensor: torch.Tensor, noise_init: torch.Tensor):
        """Return (final_action (T_eval, 8, 8), ode_path (11, T_eval, 8, 8)) in unnormalized joint/gripper units."""
        traj = noise_init.clone()
        t_grid = torch.linspace(0.0, 1.0, fm_model.num_inference_steps + 1, device=DEVICE)
        path = [fm_model.normalizer["action"].unnormalize(traj)[:, H_hist - 1 :].cpu().numpy()]
        with torch.no_grad():
            for i in range(fm_model.num_inference_steps):
                t0 = t_grid[i].expand(T_eval)
                t1 = t_grid[i + 1].expand(T_eval)
                dt = (t1 - t0).view(-1, 1, 1)
                tm = t0 + 0.5 * (t1 - t0)
                v0 = fm_model.model(traj, t0, global_cond=gc_tensor)
                traj_mid = traj + v0 * (0.5 * dt)
                vm = fm_model.model(traj_mid, tm, global_cond=gc_tensor)
                traj = traj + vm * dt
                path.append(fm_model.normalizer["action"].unnormalize(traj)[:, H_hist - 1 :].cpu().numpy())
        return path[-1], np.stack(path, axis=0)

    act_full_pred, path_full = run_ode_rollout(make_global_cond(1, 1, 1), noises[0])
    act_no_sc, path_no_sc = run_ode_rollout(make_global_cond(0, 1, 1), noises[0])
    act_no_wr, path_no_wr = run_ode_rollout(make_global_cond(1, 0, 1), noises[0])
    act_no_st, path_no_st = run_ode_rollout(make_global_cond(1, 1, 0), noises[0])

    # ===================== 5. Spatial Velocity-Field Gradient Saliency: FM-DiT (SigLIP2 4x4) vs ODE-v7 (Unfrozen DINOv3 28x38) =====================
    print("Computing exact artifact-free 4x4 Spatial Velocity Gradient Saliency for FM-DiT (tau=0.1 vs tau=0.85)...")
    def fm_spatial_velocity_saliency(ti_list: list[int], tau_val: float):
        """Backprop ||v_theta(a_tau, tau)||^2 directly to the 4x4 pooled SigLIP2 grid (zero adaptive_avg_pool2d overlap artifact!)."""
        sc_maps, wr_maps = [], []
        for ti in ti_list:
            fi = int(eval_idxs[ti])
            p = idx_to_pos[fi]
            # Exact 4x4 spatial feature grid (2, 768, 4, 4) actually consumed by fm_model.obs_encoder!
            pooled_4x4 = torch.stack([feat_sc_all[p], feat_wr_all[p]], dim=0).to(DEVICE).reshape(2, 768, 4, 4).detach().clone().requires_grad_(True)
            flat_feat = pooled_4x4.flatten(1)                            # (2, 12288)
            p_sc_cur = fm_model.obs_encoder.visual[0](flat_feat[0:1])    # (1, 128)
            p_wr_cur = fm_model.obs_encoder.visual[1](flat_feat[1:2])    # (1, 128)

            # Assemble 3-step history cond (only latest step carries spatial grid grad)
            c_sc_seq = torch.cat([proj_sc[ti : ti + 1, : H_hist - 1].detach(), p_sc_cur.unsqueeze(1)], dim=1)
            c_wr_seq = torch.cat([proj_wr[ti : ti + 1, : H_hist - 1].detach(), p_wr_cur.unsqueeze(1)], dim=1)
            c_st_seq = n_state[ti : ti + 1].detach()
            gc = torch.cat([c_sc_seq, c_wr_seq, c_st_seq], dim=-1).reshape(1, -1)

            g_acc = torch.zeros_like(pooled_4x4)
            tau_t = torch.tensor([tau_val], device=DEVICE)
            for m in range(3):
                a_tau = (1.0 - tau_val) * noises[m, ti : ti + 1] + tau_val * n_act_gt[ti : ti + 1]
                v_pred = fm_model.model(a_tau, tau_t, global_cond=gc)[:, H_hist - 1 :]
                scalar = (v_pred ** 2).sum()
                grad = torch.autograd.grad(scalar, pooled_4x4, retain_graph=(m < 2))[0]
                g_acc += (grad * pooled_4x4).abs()
            sal = g_acc.sum(dim=1).detach().cpu().numpy()  # (2, 4, 4)
            sc_maps.append(sal[0]); wr_maps.append(sal[1])
        return np.stack(sc_maps), np.stack(wr_maps)

    # Also load ODE-v7 (Unfrozen DINOv3 + 28x38 HighResGeoStem!) for side-by-side spatial velocity gradient + 3-stream Shapley comparison!
    print("Loading ODE-v7 (Unfrozen DINOv3 + 28x38 GeoStem) for high-res spatial velocity saliency + 3-stream Shapley...")
    v7_payload = torch.load(V7_CKPT, map_location="cpu", weights_only=True)
    v7_cfg = v7_payload["config"]
    v7_model = make_policy(v7_cfg, "ode", pretrained_vision=False)
    v7_model.load_state_dict(v7_payload["model"])
    v7_model.to(DEVICE).eval()

    def ode_v7_spatial_saliency_and_shapley(ti_list: list[int]):
        """Backprop continuous ODE velocity field ||f_theta(a0, s | c)||^2 to 28x38 fused spatial map AND collect per-stream embeddings for exact ODE-v7 Shapley."""
        sc_maps, wr_maps = [], []
        v7_sc_list, v7_wr_list, v7_st_list, v7_na0_list, v7_s_list = [], [], [], [], []
        enc = v7_model.obs_encoder
        H_v7 = int(v7_cfg["history_frames"])  # 2
        W_cam = int(enc.width)                # 320
        p_act = v7_model.normalizer["action"].params_dict
        for ti in ti_list:
            fi = int(eval_idxs[ti])
            frames_idx = [max(0, fi - (H_v7 - 1 - h)) for h in range(H_v7)]
            rgb_w = np.stack([np.stack([sc_full[k], wr_full[k]], axis=0) for k in frames_idx], axis=0)  # (2, 2, 240, 320, 3)
            st_w = state23_full[frames_idx]  # (2, 23)
            rgb_t = torch.from_numpy(rgb_w).unsqueeze(0).to(DEVICE, dtype=torch.float32)
            st_t = torch.from_numpy(st_w).unsqueeze(0).to(DEVICE, dtype=torch.float32)

            captured = {}
            hooks = []
            for cam_i in range(2):
                def _mk_hook(ci):
                    def _h(mod, inp, out):
                        out.retain_grad()
                        captured[ci] = out
                    return _h
                hooks.append(enc.readout[cam_i].refine.register_forward_hook(_mk_hook(cam_i)))

            v7_model.zero_grad(set_to_none=True)
            nobs = v7_model.normalizer.normalize({"rgb": rgb_t, "agent_pos": st_t})
            this_nobs = {"rgb": nobs["rgb"][:, :H_v7].reshape(-1, *nobs["rgb"].shape[2:]),
                         "agent_pos": nobs["agent_pos"][:, :H_v7].reshape(-1, nobs["agent_pos"].shape[-1])}
            enc_out = enc(this_nobs)  # (H_v7, 320+320+23)
            v7_sc_list.append(enc_out[:, :W_cam].detach())
            v7_wr_list.append(enc_out[:, W_cam : 2 * W_cam].detach())
            v7_st_list.append(enc_out[:, 2 * W_cam :].detach())

            c = v7_model.cond_net(enc_out.reshape(1, -1))
            s = v7_model._field_s(nobs["agent_pos"][:, H_v7 - 1])
            a0_raw = torch.from_numpy(measured_j7[fi : fi + 1]).to(DEVICE)
            na0 = a0_raw * p_act["scale"][:7] + p_act["offset"][:7]
            if v7_model.grip_ode:
                g0_raw = torch.tensor([[act_full[max(0, fi - 1), 7]]], device=DEVICE, dtype=torch.float32)
                ng0 = g0_raw * p_act["scale"][7:8] + p_act["offset"][7:8]
                na0 = torch.cat([na0, ng0], dim=-1)
            v7_na0_list.append(na0.detach()[0])
            v7_s_list.append(s.detach()[0])

            vel = v7_model.field(na0, s, c)
            loss = (vel ** 2).sum()
            loss.backward()

            for ci, dst_lst in ((0, sc_maps), (1, wr_maps)):
                ft_full = captured[ci]
                ft = ft_full[-1].float()       # (128, 28, 38)
                gr = ft_full.grad[-1].float()  # (128, 28, 38)
                sal = (gr * ft).abs().sum(dim=0).detach().cpu().numpy()
                dst_lst.append(sal)
            for hk in hooks:
                hk.remove()

        # Exact 3-stream Shapley on ODE-v7 velocity field across all frames!
        v7_sc_all = torch.stack(v7_sc_list, dim=0)   # (T, 2, 320)
        v7_wr_all = torch.stack(v7_wr_list, dim=0)   # (T, 2, 320)
        v7_st_all = torch.stack(v7_st_list, dim=0)   # (T, 2, 23)
        v7_na0_all = torch.stack(v7_na0_list, dim=0) # (T, 8)
        v7_s_all = torch.stack(v7_s_list, dim=0)     # (T, 0 or 23)
        b_sc0 = v7_sc_all.mean(dim=0, keepdim=True)
        b_wr0 = v7_wr_all.mean(dim=0, keepdim=True)
        b_st0 = v7_st_all.mean(dim=0, keepdim=True)

        with torch.no_grad():
            def _v7_vel(b0, b1, b2):
                x0 = v7_sc_all if b0 else b_sc0.expand_as(v7_sc_all)
                x1 = v7_wr_all if b1 else b_wr0.expand_as(v7_wr_all)
                x2 = v7_st_all if b2 else b_st0.expand_as(v7_st_all)
                feat_sub = torch.cat([x0, x1, x2], dim=-1).reshape(len(ti_list), -1)
                c_sub = v7_model.cond_net(feat_sub)
                return v7_model._f(v7_na0_all, v7_s_all, c_sub)

            vf7 = _v7_vel(1, 1, 1)
            c_full7 = v7_model.cond_net(torch.cat([v7_sc_all, v7_wr_all, v7_st_all], dim=-1).reshape(len(ti_list), -1))
            n_pred7 = v7_model.integrate(v7_na0_all, v7_s_all, c_full7, n_steps=8)  # (T, 8, 8)
            pred7 = v7_model.normalizer["action"].unnormalize(n_pred7).cpu().numpy()
            gt7 = np.stack([act_full[int(eval_idxs[ti]) : int(eval_idxs[ti]) + 8] for ti in ti_list], axis=0)
            v7_ol_j7_mae = float(np.abs(pred7[:, :, :7] - gt7[:, :, :7]).mean())

            err7 = {}
            for b0 in (0, 1):
                for b1 in (0, 1):
                    for b2 in (0, 1):
                        vs7 = _v7_vel(b0, b1, b2)
                        err7[(b0, b1, b2)] = torch.linalg.norm(vf7 - vs7, dim=-1).cpu().numpy()
            char7 = {k: err7[(0, 0, 0)] - err7[k] for k in err7}
            sh7 = np.maximum(exact_shapley_3(char7), 0.0)  # (3, T)
            sh7_pct = 100.0 * sh7 / (sh7.sum(axis=0, keepdims=True) + 1e-8)

        return np.stack(sc_maps), np.stack(wr_maps), sh7_pct, {
            "v7_open_loop_j7_mae_rad": v7_ol_j7_mae,
            "v7_rms_scene": float(v7_sc_all.pow(2).mean().sqrt().item()),
            "v7_rms_wrist": float(v7_wr_all.pow(2).mean().sqrt().item()),
            "v7_rms_state": float(v7_st_all.pow(2).mean().sqrt().item()),
        }

    # Pick 5 iconic phases along episode_0000!
    phase_targets = [
        int(close_idx * 0.45),
        close_idx,
        int(close_idx + (release_idx - close_idx) * 0.45),
        int(release_idx - 22),  # Tight socket insertion right before release!
        min(L - 15, release_idx + 12),
    ]
    key_tis = [int(np.argmin(np.abs(eval_idxs - pt))) for pt in phase_targets]
    key_lbls = [
        f"t={t_eval[key_tis[0]]:.1f}s\nApproach",
        f"t={t_eval[key_tis[1]]:.1f}s\nGrasp Charger",
        f"t={t_eval[key_tis[2]]:.1f}s\nCarry to Wall",
        f"t={t_eval[key_tis[3]]:.1f}s\nSocket Align & Plug ★",
        f"t={t_eval[key_tis[4]]:.1f}s\nRelease",
    ]
    plug_ti = key_tis[3]

    # Compute spatial velocity saliency on ALL T_eval frames for the dynamic MP4 video + filmstrip!
    all_tis = list(range(T_eval))
    print(f"Computing spatial velocity saliency across all {T_eval} frames for MP4 video...")
    fm_sal_early_sc, fm_sal_early_wr = fm_spatial_velocity_saliency(key_tis, tau_val=0.10)
    fm_sal_late_sc, fm_sal_late_wr = fm_spatial_velocity_saliency(all_tis, tau_val=0.85)
    v7_sal_sc, v7_sal_wr, v7_sh_pct, v7_rms = ode_v7_spatial_saliency_and_shapley(all_tis)
    v7_crop_box = (8, 232, 8, 312)  # exact center crop (224, 304) from (240, 320) in UnfrozenHybridObsEncoder!

    fm_rms = {
        "fm_rms_scene_proj": float(proj_sc.pow(2).mean().sqrt().item()),
        "fm_rms_wrist_proj": float(proj_wr.pow(2).mean().sqrt().item()),
        "fm_rms_state_norm": float(n_state.pow(2).mean().sqrt().item()),
        "fm_std_scene_proj": float(proj_sc.std(dim=0).mean().item()),
        "fm_std_wrist_proj": float(proj_wr.std(dim=0).mean().item()),
        "fm_std_state_norm": float(n_state.std(dim=0).mean().item()),
    }

    # ===================== 6. Render FIG FM-1: Velocity-Field Shapley (t, tau, DoF, Counterfactual ODE) =====================
    print("Rendering fig_fm1_velocity_field_shapley.png ...")
    fig = plt.figure(figsize=(20.8, 11.0), dpi=250, facecolor="white")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.30, 1.22, 1.18], height_ratios=[1.0, 1.0], wspace=0.42, hspace=0.40)
    fig.suptitle(
        "Flow-Matching Velocity-Field Attribution I: Exact 3-Stream Shapley Across Task Time (t), Flow Time (τ), Action DoFs & Counterfactual ODE",
        fontsize=13.8, fontweight="bold", y=0.98, color="#0f172a"
    )

    cols3 = ["#2563eb", "#0d9488", "#ea580c"]
    lbls3 = ["Scene RGB (SigLIP2)", "Wrist RGB (SigLIP2)", "Proprioception (16D State)"]

    # Panel A (Top-Left): Task-Time t Stacked Shapley % Share (averaged over tau)
    ax_t = fig.add_subplot(gs[0, 0])
    sh_t = shap_pos[:, :, :, 0].mean(axis=1)  # (3, T_eval)
    sh_t_pct = 100.0 * sh_t / (sh_t.sum(axis=0, keepdims=True) + 1e-8)
    ax_t.stackplot(t_eval, sh_t_pct[0], sh_t_pct[1], sh_t_pct[2], colors=cols3, labels=lbls3, alpha=0.84)
    ax_t.axvline(t_sec_full[close_idx], color="white", ls="--", lw=1.6)
    ax_t.axvline(t_sec_full[release_idx], color="white", ls=":", lw=1.8)
    ax_t.text(t_sec_full[close_idx] + 0.5, 91, "Grasp", color="white", fontsize=8.8, fontweight="bold")
    ax_t.text(t_sec_full[release_idx] - 6.6, 91, "Plug→Release", color="white", fontsize=8.8, fontweight="bold")
    ax_t.set_ylim(0, 100); ax_t.set_xlim(t_eval[0], t_eval[-1])
    ax_t.set_ylabel("Exact Shapley Share [%]", fontsize=9.4)
    ax_t.set_title("A. FM-DiT Task-Time Velocity Attribution Relay (Avg over τ)", fontsize=10.4, fontweight="bold")
    ax_t.legend(loc="lower left", fontsize=8.0, framealpha=0.94)

    # Panel B (Bottom-Left): 2D (t x tau) Scene RGB Share (%) — clearly reveals the visual relay vs Wrist dominance!
    ax_2d = fig.add_subplot(gs[1, 0])
    sc_share_2d = 100.0 * shap_pos[0, :, :, 0] / (shap_pos[:, :, :, 0].sum(axis=0) + 1e-8)
    im_2d = ax_2d.imshow(sc_share_2d, aspect="auto", origin="lower", cmap="plasma", vmin=0, vmax=30, extent=[t_eval[0], t_eval[-1], taus[0], taus[-1]])
    ax_2d.axvline(t_sec_full[close_idx], color="white", ls="--", lw=1.4)
    ax_2d.axvline(t_sec_full[release_idx], color="white", ls=":", lw=1.6)
    ax_2d.set_xlabel("Episode Execution Time t [s]", fontsize=9.4)
    ax_2d.set_ylabel("Flow Denoising Time τ (0=Noise → 1=Clean)", fontsize=9.0)
    ax_2d.set_title("B. 2D (t × τ) Scene RGB Share [%] in Velocity Field v_θ(a_τ, τ)", fontsize=10.3, fontweight="bold")
    cbar_2d = plt.colorbar(im_2d, ax=ax_2d, fraction=0.044, pad=0.025)
    cbar_2d.set_label("Scene RGB Share [%]", fontsize=8.6)

    # Panel C (Top-Middle): Flow-Matching Schedule Across tau + Inset comparing FM-DiT vs ODE-v7 3-Stream Shapley!
    ax_tau = fig.add_subplot(gs[0, 1])
    sh_tau_mag = shap_pos[:, :, :, 0].mean(axis=2)  # (3, N_tau)
    sh_tau_pct = 100.0 * sh_tau_mag / (sh_tau_mag.sum(axis=0, keepdims=True) + 1e-8)
    short_lbls = ["Scene", "Wrist", "State"]
    for i in range(3):
        ax_tau.plot(taus, sh_tau_pct[i], "-o", color=cols3[i], lw=2.3, markersize=5.2, label=f"{short_lbls[i]} ({sh_tau_pct[i].mean():.1f}%)")
    ax_tau.set_ylim(-4, 102)
    ax_tau.set_xlabel("Flow Denoising Time τ (0=Pure Noise → 1=Final Action)", fontsize=9.0)
    ax_tau.set_ylabel("Velocity Shapley Share [%]", fontsize=9.4)
    ax_tau.set_title("C. FM-DiT Conditioning Schedule Across τ (+ ODE-v7 Compare)", fontsize=10.2, fontweight="bold")
    ax_tau.grid(True, alpha=0.3)
    ax_tau.legend(fontsize=7.9, loc="center left", bbox_to_anchor=(0.01, 0.50), framealpha=0.94)

    # Inset bar comparing FM-DiT vs ODE-v7 mean 3-stream Shapley shares!
    ax_in = ax_tau.inset_axes([0.42, 0.28, 0.54, 0.44])
    fm_means = [sh_t_pct[0].mean(), sh_t_pct[1].mean(), sh_t_pct[2].mean()]
    v7_means = [v7_sh_pct[0].mean(), v7_sh_pct[1].mean(), v7_sh_pct[2].mean()]
    x_in = np.arange(3)
    w_in = 0.36
    ax_in.bar(x_in - w_in / 2, fm_means, width=w_in, color="#94a3b8", edgecolor="#334155", lw=0.8, label="FM-DiT (SigLIP2)")
    ax_in.bar(x_in + w_in / 2, v7_means, width=w_in, color=cols3, edgecolor="#0f172a", lw=0.8, label="ODE-v7 (DINOv3)")
    for xi, (fv, vv) in enumerate(zip(fm_means, v7_means)):
        ax_in.text(xi - w_in / 2, fv + 2, f"{fv:.0f}%", ha="center", va="bottom", fontsize=6.6, color="#334155", fontweight="bold")
        ax_in.text(xi + w_in / 2, vv + 2, f"{vv:.0f}%", ha="center", va="bottom", fontsize=6.6, color="#0f172a", fontweight="bold")
    ax_in.set_xticks(x_in); ax_in.set_xticklabels(["Scene", "Wrist", "State"], fontsize=7.6, fontweight="bold")
    ax_in.set_ylim(0, 108); ax_in.set_yticks([0, 50, 100]); ax_in.tick_params(axis="y", labelsize=7.0)
    ax_in.set_title("Mean Share: Gray=FM-DiT | Color=ODE-v7", fontsize=7.4, fontweight="bold", pad=3)
    ax_in.set_facecolor("#f8fafc"); ax_in.grid(axis="y", alpha=0.25)

    # Panel D (Bottom-Middle): 3 Streams x 3 Action DoF Groups Division-of-Labor Heatmap!
    ax_dof = fig.add_subplot(gs[1, 1])
    dof_raw = shap_pos[:, :, :, 1:4].mean(axis=(1, 2))  # (3 streams, 3 DoFs)
    dof_pct = 100.0 * dof_raw / (dof_raw.sum(axis=0, keepdims=True) + 1e-8)
    im_dof = ax_dof.imshow(dof_pct, cmap="YlGnBu", vmin=0, vmax=95, aspect="auto")
    ax_dof.set_xticks(np.arange(3)); ax_dof.set_xticklabels(["Arm Base\n(J1–J4 Pos)", "Wrist Align\n(J5–J7 Rot)", "Gripper\n(Open/Close)"], fontsize=8.8, fontweight="bold")
    ax_dof.set_yticks(np.arange(3)); ax_dof.set_yticklabels(["Scene RGB", "Wrist RGB", "16D State"], fontsize=9.2, fontweight="bold")
    ax_dof.set_title("D. FM-DiT Stream × Action DoF Division of Labor\n(Column-Normalized Shapley Share %)", fontsize=10.2, fontweight="bold")
    for r in range(3):
        for c in range(3):
            v = dof_pct[r, c]
            ax_dof.text(c, r, f"{v:.1f}%", ha="center", va="center", fontsize=11, fontweight="bold", color="white" if v > 50 else "#0f172a")
    cbar_dof = plt.colorbar(im_dof, ax=ax_dof, fraction=0.044, pad=0.025)
    cbar_dof.set_label("Share [%]", fontsize=8.6)

    # Panel E (Right Col): Counterfactual ODE Rollouts at Socket Insertion + Global Episode Action Shift
    gs_e = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 2], hspace=0.42)
    ax_cf1 = fig.add_subplot(gs_e[0])
    err_sc_ep = np.linalg.norm(act_no_sc[:, :, :7] - act_full_pred[:, :, :7], axis=(1, 2))
    err_wr_ep = np.linalg.norm(act_no_wr[:, :, :7] - act_full_pred[:, :, :7], axis=(1, 2))
    err_st_ep = np.linalg.norm(act_no_st[:, :, :7] - act_full_pred[:, :, :7], axis=(1, 2))
    ax_cf1.plot(t_eval, err_sc_ep, color=cols3[0], lw=2.0, label=f"−Scene (Mean={err_sc_ep.mean():.2f} rad)")
    ax_cf1.plot(t_eval, err_wr_ep, color=cols3[1], lw=2.0, label=f"−Wrist (Mean={err_wr_ep.mean():.2f} rad)")
    ax_cf1.plot(t_eval, err_st_ep, color=cols3[2], lw=2.0, label=f"−State (Mean={err_st_ep.mean():.2f} rad)")
    ax_cf1.axvline(t_eval[plug_ti], color="#dc2626", ls=":", lw=1.4, label="Plug Align ★")
    ax_cf1.set_ylabel("Terminal ODE Chunk Shift [rad]", fontsize=8.8)
    ax_cf1.set_title("E1. Counterfactual ODE Trajectory Divergence Over Episode", fontsize=10.0, fontweight="bold")
    ax_cf1.grid(True, alpha=0.3); ax_cf1.legend(fontsize=7.8, loc="upper right")

    ax_cf2 = fig.add_subplot(gs_e[1])
    tau_ode = np.linspace(0.0, 1.0, fm_model.num_inference_steps + 1)
    p_sc_tau = np.linalg.norm(path_no_sc[:, plug_ti, :, :7] - path_full[:, plug_ti, :, :7], axis=(1, 2))
    p_wr_tau = np.linalg.norm(path_no_wr[:, plug_ti, :, :7] - path_full[:, plug_ti, :, :7], axis=(1, 2))
    p_st_tau = np.linalg.norm(path_no_st[:, plug_ti, :, :7] - path_full[:, plug_ti, :, :7], axis=(1, 2))
    ax_cf2.plot(tau_ode, p_sc_tau, "-o", color=cols3[0], lw=2.2, markersize=4.5, label="ODE Drift without Scene")
    ax_cf2.plot(tau_ode, p_wr_tau, "-s", color=cols3[1], lw=2.2, markersize=4.5, label="ODE Drift without Wrist")
    ax_cf2.plot(tau_ode, p_st_tau, "-^", color=cols3[2], lw=2.2, markersize=4.5, label="ODE Drift without State")
    ax_cf2.set_xlabel("Midpoint ODE Integration Step τ (0 → 1)", fontsize=9.0)
    ax_cf2.set_ylabel("Accumulated ODE Drift [rad]", fontsize=8.8)
    ax_cf2.set_title(f"E2. Counterfactual ODE Drift Accumulation at Plugging (t={t_eval[plug_ti]:.1f}s)", fontsize=9.8, fontweight="bold")
    ax_cf2.grid(True, alpha=0.3); ax_cf2.legend(fontsize=7.8, loc="upper left")

    fig.savefig(OUT_DIR / "fig_fm1_velocity_field_shapley.png", bbox_inches="tight", dpi=250)
    plt.close(fig)
    print("Saved fig_fm1_velocity_field_shapley.png")

    # ===================== 7. Render FIG FM-2: Spatial Velocity Saliency (FM-DiT SigLIP2 4x4 vs ODE-v7 Unfrozen DINOv3 28x38) =====================
    print("Rendering fig_fm2_spatial_velocity_saliency.png ...")
    fig = plt.figure(figsize=(18.8, 12.6), dpi=240, facecolor="white")
    gs = gridspec.GridSpec(6, 5, wspace=0.08, hspace=0.22)
    fig.suptitle(
        "Flow-Matching Velocity-Field Attribution II: Exact Spatial Gradient ||∂v_θ/∂x||  (FM-DiT SigLIP2 4×4 vs. ODE-v7 Unfrozen DINOv3 28×38)",
        fontsize=13.4, fontweight="bold", y=0.982, color="#0f172a"
    )
    r_lbls = [
        "Scene RGB\nFM-DiT (SigLIP2 4×4)\nEarly Flow τ=0.1",
        "Scene RGB\nFM-DiT (SigLIP2 4×4)\nLate Flow τ=0.85",
        "Scene RGB\nODE-v7 (DINOv3 28×38)\nAction Velocity Grad",
        "Wrist RGB\nFM-DiT (SigLIP2 4×4)\nEarly Flow τ=0.1",
        "Wrist RGB\nFM-DiT (SigLIP2 4×4)\nLate Flow τ=0.85",
        "Wrist RGB\nODE-v7 (DINOv3 28×38)\nAction Velocity Grad",
    ]
    for ci, (kti, kl) in enumerate(zip(key_tis, key_lbls)):
        fi = int(eval_idxs[kti])
        sc_img = sc_full[fi]
        wr_img = wr_full[fi]
        imgs_col = [
            overlay_heatmap(sc_img, fm_sal_early_sc[ci], alpha=0.60),
            overlay_heatmap(sc_img, fm_sal_late_sc[kti], alpha=0.60),
            overlay_heatmap(sc_img, v7_sal_sc[kti], alpha=0.62, crop_box=v7_crop_box),
            overlay_heatmap(wr_img, fm_sal_early_wr[ci], alpha=0.60),
            overlay_heatmap(wr_img, fm_sal_late_wr[kti], alpha=0.60),
            overlay_heatmap(wr_img, v7_sal_wr[kti], alpha=0.62, crop_box=v7_crop_box),
        ]
        for ri, im_arr in enumerate(imgs_col):
            ax = fig.add_subplot(gs[ri, ci])
            ax.imshow(im_arr)
            ax.set_xticks([]); ax.set_yticks([])
            if ri == 0:
                ax.set_title(kl, fontsize=9.8, fontweight="bold", color="#0f766e" if ci == 3 else "#0f172a")
            if ci == 0:
                col_t = "#0f766e" if ri in (2, 5) else "#b91c1c"
                ax.set_ylabel(r_lbls[ri], fontsize=8.5, fontweight="bold", color=col_t)

    fig.savefig(OUT_DIR / "fig_fm2_spatial_velocity_saliency.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print("Saved fig_fm2_spatial_velocity_saliency.png")

    # ===================== 8. Render Synchronized Dynamic Video MP4 =====================
    print("Rendering video_fm_velocity_attribution.mp4 ...")
    tw, th = 272, 204
    pad = 10
    vw = pad * 4 + tw * 3 + 254
    vh = 36 + 22 + th + pad + 22 + th + pad * 2
    frames_mp4 = []
    for ti in range(T_eval):
        fi = int(eval_idxs[ti])
        sc_img = sc_full[fi]
        wr_img = wr_full[fi]
        canvas = Image.new("RGB", (vw, vh), (15, 23, 42))
        dr = ImageDraw.Draw(canvas)
        ph = "Approach" if fi < close_idx else ("Grasp & Carry" if fi < release_idx - 60 else ("Socket Alignment & Plug" if fi < release_idx else "Release & Retreat"))
        dr.text((pad, 8), f"Flow-Matching / ODE Velocity-Field Attribution (t = {t_eval[ti]:.2f}s | {ph} | Grip={grip_cmd[fi]:+.2f})", fill=(248, 250, 252))

        y0 = 36 + 22
        y1 = y0 + th + pad + 22
        top_tiles = [
            (sc_img, "Scene Input RGB", (226, 232, 240)),
            (overlay_heatmap(sc_img, fm_sal_late_sc[ti], 0.60), "FM-DiT (SigLIP2 4×4) ||∂v/∂x||", (248, 113, 113)),
            (overlay_heatmap(sc_img, v7_sal_sc[ti], 0.62, crop_box=v7_crop_box), "ODE-v7 (DINOv3 28×38) ||∂v/∂x||", (94, 234, 212)),
        ]
        bot_tiles = [
            (wr_img, "Wrist Input RGB", (226, 232, 240)),
            (overlay_heatmap(wr_img, fm_sal_late_wr[ti], 0.60), "FM-DiT (SigLIP2 4×4) ||∂v/∂x||", (248, 113, 113)),
            (overlay_heatmap(wr_img, v7_sal_wr[ti], 0.62, crop_box=v7_crop_box), "ODE-v7 (DINOv3 28×38) ||∂v/∂x||", (94, 234, 212)),
        ]
        for ci, (arr, lbl, col) in enumerate(top_tiles):
            x0 = pad + ci * (tw + pad)
            dr.text((x0 + 4, y0 - 18), lbl, fill=col)
            canvas.paste(Image.fromarray(arr).resize((tw, th), Image.BILINEAR), (x0, y0))
        for ci, (arr, lbl, col) in enumerate(bot_tiles):
            x0 = pad + ci * (tw + pad)
            dr.text((x0 + 4, y1 - 18), lbl, fill=col)
            canvas.paste(Image.fromarray(arr).resize((tw, th), Image.BILINEAR), (x0, y1))

        # Right live Shapley comparison panel (Top: FM-DiT, Bottom: ODE-v7)!
        rx0 = pad * 4 + tw * 3
        dr.text((rx0, y0 - 18), "FM-DiT (SigLIP2) Live Shapley", fill=(248, 113, 113))
        bar_names = [("Scene RGB", sh_t_pct[0, ti], (37, 99, 235)),
                     ("Wrist RGB", sh_t_pct[1, ti], (13, 148, 136)),
                     ("16D State", sh_t_pct[2, ti], (234, 88, 12))]
        for bi, (bn, bp, bcol) in enumerate(bar_names):
            by = y0 + 18 + bi * 54
            dr.text((rx0, by), f"{bn}: {bp:.1f}%", fill=(241, 245, 249))
            dr.rectangle([rx0, by + 18, rx0 + 225, by + 36], fill=(30, 41, 59))
            bw = int(round(2.25 * min(100.0, bp)))
            dr.rectangle([rx0, by + 18, rx0 + bw, by + 36], fill=bcol)

        dr.text((rx0, y1 - 18), "ODE-v7 (DINOv3) Live Shapley", fill=(94, 234, 212))
        v7_bars = [("Scene RGB", v7_sh_pct[0, ti], (37, 99, 235)),
                   ("Wrist RGB", v7_sh_pct[1, ti], (13, 148, 136)),
                   ("23D State", v7_sh_pct[2, ti], (234, 88, 12))]
        for bi, (bn, bp, bcol) in enumerate(v7_bars):
            by = y1 + 18 + bi * 54
            dr.text((rx0, by), f"{bn}: {bp:.1f}%", fill=(241, 245, 249))
            dr.rectangle([rx0, by + 18, rx0 + 225, by + 36], fill=(30, 41, 59))
            bw = int(round(2.25 * min(100.0, bp)))
            dr.rectangle([rx0, by + 18, rx0 + bw, by + 36], fill=bcol)

        frames_mp4.append(np.asarray(canvas))
    write_mp4(frames_mp4, OUT_DIR / "video_fm_velocity_attribution.mp4", fps=15.0)
    print("Saved video_fm_velocity_attribution.mp4")

    gt_exec = win_act_gt[:, H_hist - 1 :].numpy()  # (T_eval, 8, 8)
    open_loop_j7_mae = float(np.abs(act_full_pred[:, :, :7] - gt_exec[:, :, :7]).mean())
    open_loop_grip_mae = float(np.abs(act_full_pred[:, :, 7] - gt_exec[:, :, 7]).mean())

    phase_masks = {
        "approach": eval_idxs < close_idx,
        "grasp_carry": (eval_idxs >= close_idx) & (eval_idxs < release_idx - 60),
        "plug_align": (eval_idxs >= release_idx - 60) & (eval_idxs < release_idx),
        "release": eval_idxs >= release_idx,
    }
    phase_shapley_fm, phase_shapley_v7 = {}, {}
    for pname, pmask in phase_masks.items():
        if pmask.any():
            phase_shapley_fm[pname] = {
                "scene": float(sh_t_pct[0, pmask].mean()),
                "wrist": float(sh_t_pct[1, pmask].mean()),
                "state": float(sh_t_pct[2, pmask].mean()),
            }
            phase_shapley_v7[pname] = {
                "scene": float(v7_sh_pct[0, pmask].mean()),
                "wrist": float(v7_sh_pct[1, pmask].mean()),
                "state": float(v7_sh_pct[2, pmask].mean()),
            }

    raw_sh_t = shap[:, :, :, 0].mean(axis=1)
    summary = {
        "episode_info": {
            "L": int(L),
            "duration_s": float(t_sec_full[-1]),
            "grasp_step": int(close_idx),
            "grasp_s": float(t_sec_full[close_idx]),
            "release_step": int(release_idx),
            "release_s": float(t_sec_full[release_idx]),
            "plug_align_s": float(t_eval[plug_ti]),
        },
        "fm_open_loop_mae": {
            "joints_rad": open_loop_j7_mae,
            "gripper": open_loop_grip_mae,
        },
        "fm_mean_shapley_pct": {
            "scene": float(sh_t_pct[0].mean()),
            "wrist": float(sh_t_pct[1].mean()),
            "state": float(sh_t_pct[2].mean()),
        },
        "ode_v7_mean_shapley_pct": {
            "scene": float(v7_sh_pct[0].mean()),
            "wrist": float(v7_sh_pct[1].mean()),
            "state": float(v7_sh_pct[2].mean()),
        },
        "feature_rms_audit": {**fm_rms, **v7_rms},
        "fm_raw_signed_shapley_mean": {
            "scene": float(raw_sh_t[0].mean()),
            "wrist": float(raw_sh_t[1].mean()),
            "state": float(raw_sh_t[2].mean()),
            "frac_negative": float((shap[:, :, :, 0] < 0).mean()),
        },
        "fm_phase_shapley_pct": phase_shapley_fm,
        "ode_v7_phase_shapley_pct": phase_shapley_v7,
        "fm_tau_schedule_pct": {
            "taus": taus.tolist(),
            "scene": sh_tau_pct[0].tolist(),
            "wrist": sh_tau_pct[1].tolist(),
            "state": sh_tau_pct[2].tolist(),
        },
        "fm_dof_share_pct": {
            "rows": ["scene", "wrist", "state"],
            "cols": ["arm_base_j1_4", "wrist_orient_j5_7", "gripper"],
            "matrix": dof_pct.tolist(),
        },
        "counterfactual_ode_shift_rad_mean": {
            "minus_scene": float(err_sc_ep.mean()),
            "minus_wrist": float(err_wr_ep.mean()),
            "minus_state": float(err_st_ep.mean()),
        },
        "counterfactual_ode_plug_drift_final_rad": {
            "minus_scene": float(p_sc_tau[-1]),
            "minus_wrist": float(p_wr_tau[-1]),
            "minus_state": float(p_st_tau[-1]),
        },
    }
    (OUT_DIR / "summary_fm_attribution.json").write_text(json.dumps(summary, indent=2))
    print("FM_SUMMARY:", json.dumps(summary, indent=2))
    print("FM_VELOCITY_ATTRIBUTION_COMPLETE")


if __name__ == "__main__":
    main()
