"""Dynamic Trajectory Feature Analysis inspired by arXiv:2611.15448 (SCT/SIT & SIC) + Temporal Process Tracking.

Generates:
  1) video_dynamics_rgb_vision.mp4        (Synchronized 15fps MP4: Raw + 3-PC RGB + Dynamic Change ||x(t)-x(0)|| + Cross-Frame Tracking)
  2) video_dynamics_tactile_gs_xense.mp4  (Synchronized 15fps MP4: New Calibrated GelSight Mini & XenseWS under Sparsh-DINO vs DINOv3 vs SigLIP2)
  3) fig_dyn1_rgb_temporal_sic.png        (5-Phase Filmstrip + arXiv:2611.15448 SIC Map + Background Leakage & Tracking Curves)
  4) fig_dyn2_tactile_temporal_sic.png    (5-Phase Tactile Filmstrip for GelSight Mini & XenseWS + Tactile SIC + Unpressed Leakage Curves)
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.osl_part1_single_modality import TimmViTGrid, load_sparsh

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
H5_PATH = (Path(__file__).resolve().parents[1] / "outputs/omni01_scarlett_xlr_8demos/dataset/omni01_scarlett_xlr_taxim.h5")
OUT_DIR = (Path(__file__).resolve().parents[1] / "outputs/modality_svd_omni01")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ===================== Helper Functions =====================

def colormap_rgb(arr01: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    cm = matplotlib.colormaps[cmap_name]
    rgba = cm(np.clip(arr01, 0.0, 1.0))
    return (rgba[..., :3] * 255.0).round().astype(np.uint8)


def compute_3pc_rgb_seq(toks: np.ndarray) -> np.ndarray:
    """arXiv:2611.15448 Fig 1/5 style: fit top-3 PCA across ALL timesteps T, project to smooth RGB (T, H, W, 3) uint8."""
    T, gh, gw, D = toks.shape
    X = torch.from_numpy(toks.reshape(-1, D)).to(DEVICE, dtype=torch.float32)
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    _, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    V3 = eigvecs.flip(1)[:, :3].to(torch.float32)
    P = (Xc @ V3).cpu().numpy().reshape(T, gh, gw, 3)
    # Robust 2nd-98th percentile normalization across whole episode so colors stay consistent in time!
    lo = np.percentile(P, 2, axis=(0, 1, 2), keepdims=True)
    hi = np.percentile(P, 98, axis=(0, 1, 2), keepdims=True)
    rgb = np.clip((P - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return (rgb * 255.0).round().astype(np.uint8)


def compute_dynamic_delta(toks: np.ndarray, ref_idx: int = 0) -> np.ndarray:
    """Cosine distance (1 - cos(x_t, x_ref)) per spatial patch -> scale-invariant across encoders! Shape (T, H, W)."""
    X = torch.from_numpy(toks).to(DEVICE, dtype=torch.float32)
    Xn = F.normalize(X, dim=-1)
    ref = Xn[ref_idx : ref_idx + 1]  # (1, H, W, D)
    dist = (1.0 - (Xn * ref).sum(dim=-1)).clamp(min=0.0)
    return dist.cpu().numpy()


def compute_cross_frame_tracking(toks: np.ndarray, anchor_t: int, seed_ij: tuple[int, int]) -> np.ndarray:
    """arXiv:2611.15448 Fig 1 bottom extended across time: cosine sim from seed patch at anchor_t to ALL frames."""
    X = torch.from_numpy(toks).to(DEVICE, dtype=torch.float32)
    Xn = F.normalize(X, dim=-1)
    si, sj = seed_ij
    seed = Xn[anchor_t, si, sj]  # (D,)
    sim = (Xn * seed.view(1, 1, 1, -1)).sum(dim=-1)  # (T, H, W)
    return sim.cpu().numpy()


def compute_sic_map(toks_v: np.ndarray, toks_ref: np.ndarray, t_idx: int) -> np.ndarray:
    """Exact Eq. (1) of arXiv:2611.15448: SIC(x_i^v) = (1/n) sum_j (s(x_i^v, x_j^v) - s(x_i^s, x_j^s))^2."""
    gh, gw, D = toks_v.shape[1], toks_v.shape[2], toks_v.shape[3]
    xv = F.normalize(torch.from_numpy(toks_v[t_idx].reshape(-1, D)).to(DEVICE, dtype=torch.float32), dim=-1)
    xs = F.normalize(torch.from_numpy(toks_ref[t_idx].reshape(-1, toks_ref.shape[-1])).to(DEVICE, dtype=torch.float32), dim=-1)
    Sv = xv @ xv.T
    Ss = xs @ xs.T
    sic = ((Sv - Ss) ** 2).mean(dim=-1).reshape(gh, gw).cpu().numpy()
    return sic


def write_mp4(frames: list[np.ndarray], out_mp4: Path, fps: float = 15.0):
    h, w, _ = frames[0].shape
    # Ensure even dims for yuv420p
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
        raise RuntimeError(f"ffmpeg failed on {out_mp4} with rc={rc}")


def resize_u8(arr: np.ndarray, wh: tuple[int, int], nearest: bool = False) -> Image.Image:
    return Image.fromarray(arr).resize(wh, Image.NEAREST if nearest else Image.BILINEAR)


def draw_crosshair(im: Image.Image, norm_xy: tuple[float, float], color=(34, 197, 94)):
    dr = ImageDraw.Draw(im)
    w, h = im.size
    cx, cy = int(round(norm_xy[0] * w)), int(round(norm_xy[1] * h))
    r = 7
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=2)
    dr.line([cx - r - 4, cy, cx + r + 4, cy], fill=color, width=2)
    dr.line([cx, cy - r - 4, cx, cy + r + 4], fill=color, width=2)


def main():
    stride = 2  # 15 fps -> 143 frames covering full 9.5s episode cleanly!
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_0000"]
        sc_seq = ep["observation.images.scene"][::stride]                              # (T, 240, 320, 3)
        wr_seq = ep["observation.images.wrist"][::stride]                              # (T, 240, 320, 3)
        gs_seq = ep["observation.sensors/tactile:pad_left/values"][::stride]           # (T, 120, 160, 3)
        gs_dep = ep["observation.sensors/tactile_depth:pad_left/values"][::stride, ..., 0] * 1000.0
        xs_seq = ep["observation.sensors/xense:pad_left/values"][::stride]             # (T, 210, 120, 3)
        xs_dep = ep["observation.sensors/xense_depth:pad_left/values"][::stride, ..., 0] * 1000.0
        jf_seq = ep["observation.sensors/force:jaw_6d/values"][::stride]
        aud_seq = ep["observation.sensors/audio:mic/values"][::stride, 32:, -1, 0].mean(axis=1)

    T = len(sc_seq)
    times_s = np.arange(T) * stride / 30.0
    force_mag = np.linalg.norm(jf_seq[:, :3], axis=1)
    print(f"Loaded episode_0000 at 15fps: T={T} frames ({times_s[-1]:.2f}s)")

    # Load frozen encoders
    print("Loading DINOv3, SigLIP2, Sparsh-DINO...")
    dinov3 = TimmViTGrid("vit_base_patch16_dinov3.lvd1689m").to(DEVICE).eval()
    siglip2 = TimmViTGrid("vit_base_patch16_siglip_224.v2_webli").to(DEVICE).eval()
    sparsh_dino = load_sparsh("dino")

    @torch.no_grad()
    def run_vit_seq(imgs_u8: np.ndarray, hw: tuple[int, int], model: TimmViTGrid) -> np.ndarray:
        gh, gw = hw[0] // 16, hw[1] // 16
        outs = []
        for i in range(0, len(imgs_u8), 32):
            b = F.interpolate(
                torch.from_numpy(imgs_u8[i:i+32]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0,
                size=hw, mode="bilinear", align_corners=False,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(model.forward_grid(b, gh, gw).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def run_sparsh_seq(imgs_u8: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        bg = torch.from_numpy(imgs_u8[0:1]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
        outs = []
        for i in range(0, len(imgs_u8), 32):
            c = torch.from_numpy(imgs_u8[i:i+32]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            p_idx = np.maximum(0, np.arange(i, min(len(imgs_u8), i + 32)) - 2)
            p = torch.from_numpy(imgs_u8[p_idx]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            x6 = torch.cat([torch.clamp((c - bg) + 0.5, 0.0, 1.0), torch.clamp((p - bg) + 0.5, 0.0, 1.0)], dim=1)
            x6 = (F.interpolate(x6, size=hw, mode="bilinear", align_corners=False) - 0.5) / 0.25
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(sparsh_dino.forward_spatial(x6).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    # 1. Extract High-Res Temporal Tokens!
    print("Extracting high-res 24x32 Scene RGB tokens (DINOv3 vs SigLIP2)...")
    sc_dino = run_vit_seq(sc_seq, (384, 512), dinov3)   # (T, 24, 32, 768)
    sc_sig = run_vit_seq(sc_seq, (384, 512), siglip2)   # (T, 24, 32, 768)

    print("Extracting high-res 15x20 GelSight Mini tokens (Sparsh-DINO, DINOv3, SigLIP2)...")
    gs_sp = run_sparsh_seq(gs_seq, (240, 320))          # (T, 15, 20, 768)
    gs_dv = run_vit_seq(gs_seq, (240, 320), dinov3)
    gs_sg = run_vit_seq(gs_seq, (240, 320), siglip2)

    print("Extracting high-res 21x12 OpenViTac XenseWS tokens (Sparsh-DINO, DINOv3, SigLIP2)...")
    xs_sp = run_sparsh_seq(xs_seq, (336, 192))          # (T, 21, 12, 768)
    xs_dv = run_vit_seq(xs_seq, (336, 192), dinov3)
    xs_sg = run_vit_seq(xs_seq, (336, 192), siglip2)

    # ===================== PART A: RGB VISION DYNAMICS (Scene 24x32) =====================
    # Pixel ground-truth motion mask per patch: |I_t - I_0| averaged into (T, 24, 32)
    pix_diff = np.abs(sc_seq.astype(np.float32) - sc_seq[0:1].astype(np.float32)).mean(axis=-1) / 255.0  # (T, 240, 320)
    pix_diff_grid = F.interpolate(torch.from_numpy(pix_diff).unsqueeze(1), size=(24, 32), mode="area").squeeze(1).numpy()
    # Global ever-moving mask vs strictly static background mask (table/wall that NEVER moves in the whole episode!)
    ever_moving = (pix_diff_grid.max(axis=0) > 0.04)     # (24, 32)
    strictly_static = (pix_diff_grid.max(axis=0) < 0.015)

    sc_dino_pca = compute_3pc_rgb_seq(sc_dino)
    sc_sig_pca = compute_3pc_rgb_seq(sc_sig)
    sc_dino_del = compute_dynamic_delta(sc_dino, ref_idx=0)
    sc_sig_del = compute_dynamic_delta(sc_sig, ref_idx=0)

    # Pick anchor patch right on the active moving gripper/XLR plug at mid-insertion step!
    anchor_t_rgb = 56  # ~3.73s peak insertion!
    # Find patch with strongest pixel change in lower-middle ROI (gripper/XLR plug near Scarlett port!)
    roi_mask = np.zeros((24, 32), dtype=bool)
    roi_mask[10:20, 12:24] = True
    seed_rgb_ij = np.unravel_index(np.argmax(pix_diff_grid[anchor_t_rgb] * roi_mask), (24, 32))
    seed_rgb_norm_xy = ((seed_rgb_ij[1] + 0.5) / 32.0, (seed_rgb_ij[0] + 0.5) / 24.0)
    print(f"RGB anchor seed patch at t={times_s[anchor_t_rgb]:.2f}s: ij={seed_rgb_ij}")

    sc_dino_trk = compute_cross_frame_tracking(sc_dino, anchor_t_rgb, seed_rgb_ij)
    sc_sig_trk = compute_cross_frame_tracking(sc_sig, anchor_t_rgb, seed_rgb_ij)

    # Quantitative Background Leakage Ratio over time: mean delta on strictly_static / mean delta on active_moving(t)
    leak_dino_t, leak_sig_t = [], []
    trk_contrast_dino, trk_contrast_sig = [], []
    for t in range(T):
        act = pix_diff_grid[t] > 0.045
        if act.sum() >= 6:
            leak_dino_t.append(float(sc_dino_del[t][strictly_static].mean() / (sc_dino_del[t][act].mean() + 1e-6)))
            leak_sig_t.append(float(sc_sig_del[t][strictly_static].mean() / (sc_sig_del[t][act].mean() + 1e-6)))
            trk_contrast_dino.append(float(sc_dino_trk[t][act].max() - sc_dino_trk[t][strictly_static].mean()))
            trk_contrast_sig.append(float(sc_sig_trk[t][act].max() - sc_sig_trk[t][strictly_static].mean()))
        else:
            leak_dino_t.append(np.nan); leak_sig_t.append(np.nan)
            trk_contrast_dino.append(float(sc_dino_trk[t][ever_moving].max() - sc_dino_trk[t][strictly_static].mean()))
            trk_contrast_sig.append(float(sc_sig_trk[t][ever_moving].max() - sc_sig_trk[t][strictly_static].mean()))

    # Exact arXiv:2611.15448 SIC map of SigLIP2 (using DINOv3 as SSL ref) at anchor_t_rgb!
    sic_sig_rgb = compute_sic_map(sc_sig, sc_dino, anchor_t_rgb)
    # Check correlation between static-pixel SIC and average background flicker across episode!
    bg_flicker_sig = sc_sig_del.mean(axis=0)
    sic_bg_corr = float(np.corrcoef(sic_sig_rgb[strictly_static], bg_flicker_sig[strictly_static])[0, 1])

    # Render Video 1: RGB Vision Dynamics MP4 (2 rows: DINOv3 top, SigLIP2 bottom | 4 cols: Raw/Motion, 3-PC RGB, Dynamic Delta, Cross-Frame Track)
    print("Rendering video_dynamics_rgb_vision.mp4 ...")
    tw, th = 272, 204
    pad, hdr = 10, 34
    vw = pad * 5 + tw * 4
    vh = hdr * 2 + th * 2 + pad * 3 + 28
    d_scale_dino = float(np.percentile(sc_dino_del[sc_dino_del > 1e-4], 98)) + 1e-6
    d_scale_sig = float(np.percentile(sc_sig_del[sc_sig_del > 1e-4], 98)) + 1e-6

    vid_rgb_frames = []
    for t in range(T):
        canvas = Image.new("RGB", (vw, vh), (15, 23, 42))
        dr = ImageDraw.Draw(canvas)
        phase_lbl = (
            "Approach" if times_s[t] < 1.3 else
            ("Grasp & Lift" if times_s[t] < 2.6 else
             ("Blind XLR Shroud Docking" if times_s[t] < 4.7 else
              ("Latch Release" if times_s[t] < 5.5 else "Retreat")))
        )
        dr.text((pad, 6), f"Dynamic Vision Process (t = {times_s[t]:.2f}s | {phase_lbl} | |F|={force_mag[t]:.1f}N)  —  DINOv3 (Top) vs SigLIP2 (Bottom)", fill=(248, 250, 252))

        cols_top = ["Input Scene RGB (Anchor ★)", "DINOv3: 3-PC Color (2611.15448)", "DINOv3: Change ||x(t)-x(0)||", "DINOv3: Cross-Frame Tracking"]
        cols_bot = ["True Pixel Motion |I_t - I_0|", "SigLIP2: 3-PC Color (SIT Noise)", "SigLIP2: Change (BG Flicker!)", "SigLIP2: Cross-Frame Tracking"]

        # Row 0 (DINOv3)
        y0 = 28 + hdr
        im_raw = resize_u8(sc_seq[t], (tw, th))
        if abs(t - anchor_t_rgb) <= 6:
            draw_crosshair(im_raw, seed_rgb_norm_xy, color=(34, 197, 94))
        im_d_pca = resize_u8(sc_dino_pca[t], (tw, th), nearest=True)
        im_d_del = resize_u8(colormap_rgb(sc_dino_del[t] / d_scale_dino, "inferno"), (tw, th), nearest=True)
        im_d_trk = resize_u8(colormap_rgb((sc_dino_trk[t] - 0.15) / 0.75, "viridis"), (tw, th), nearest=True)
        for ci, (im_c, ttl) in enumerate(zip([im_raw, im_d_pca, im_d_del, im_d_trk], cols_top)):
            x0 = pad + ci * (tw + pad)
            dr.text((x0 + 4, y0 - 20), ttl, fill=(94, 234, 212))
            canvas.paste(im_c, (x0, y0))

        # Row 1 (SigLIP2)
        y1 = y0 + th + pad + hdr
        im_pm = resize_u8(colormap_rgb(pix_diff[t] / 0.28, "magma"), (tw, th))
        im_s_pca = resize_u8(sc_sig_pca[t], (tw, th), nearest=True)
        im_s_del = resize_u8(colormap_rgb(sc_sig_del[t] / d_scale_sig, "inferno"), (tw, th), nearest=True)
        im_s_trk = resize_u8(colormap_rgb((sc_sig_trk[t] - 0.15) / 0.75, "viridis"), (tw, th), nearest=True)
        for ci, (im_c, ttl) in enumerate(zip([im_pm, im_s_pca, im_s_del, im_s_trk], cols_bot)):
            x0 = pad + ci * (tw + pad)
            dr.text((x0 + 4, y1 - 20), ttl, fill=(248, 113, 113) if ci > 0 else (251, 191, 36))
            canvas.paste(im_c, (x0, y1))

        vid_rgb_frames.append(np.asarray(canvas))
    write_mp4(vid_rgb_frames, OUT_DIR / "video_dynamics_rgb_vision.mp4", fps=15.0)
    print("Saved video_dynamics_rgb_vision.mp4")

    # Render Filmstrip 1: fig_dyn1_rgb_temporal_sic.png (5 key phases + SIC + Quantitative curves)
    key_ts_rgb = [10, 26, 44, 56, 86]  # 0.67s Approach, 1.73s Grasp, 2.93s Move to Shroud, 3.73s Blind Insert, 5.73s Retreat
    key_lbls = ["t=0.7s\nApproach", "t=1.7s\nGrasp XLR", "t=2.9s\nCarry to Port", "t=3.7s\nBlind Docking ★", "t=5.7s\nRelease & Retreat"]

    fig = plt.figure(figsize=(19.2, 11.4), dpi=240, facecolor="white")
    gs = gridspec.GridSpec(5, 7, width_ratios=[1, 1, 1, 1, 1, 0.22, 1.48], wspace=0.12, hspace=0.34)
    fig.suptitle(
        "Dynamic Process Analysis I (2D Vision): How Encoders Respond as the Robot Moves  (DINOv3 vs. SigLIP2 + arXiv:2611.15448 SIC)",
        fontsize=13.8, fontweight="bold", y=0.98, color="#0f172a"
    )

    row_titles = [
        "Input Scene RGB\n(True Robot Motion)",
        "DINOv3 Change\n1 − cos(x_t, x_0)\n(Quiet Static BG!)",
        "SigLIP2 Change\n1 − cos(x_t, x_0)\n(SIT BG Flicker!)",
        "DINOv3 Tracking\ncos(seed★, x_t)\n(Locks Onto Arm)",
        "SigLIP2 Tracking\ncos(seed★, x_t)\n(Scatters to SITs)",
    ]

    for ci, (kt, kl) in enumerate(zip(key_ts_rgb, key_lbls)):
        # Row 0: Raw RGB
        ax = fig.add_subplot(gs[0, ci])
        ax.imshow(sc_seq[kt])
        if kt == anchor_t_rgb:
            ax.scatter([seed_rgb_norm_xy[0] * 320], [seed_rgb_norm_xy[1] * 240], marker="*", s=160, c="#22c55e", edgecolors="black", lw=0.8)
        ax.set_title(kl, fontsize=9.8, fontweight="bold", color="#0f766e" if kt == anchor_t_rgb else "#0f172a")
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel(row_titles[0], fontsize=9.0, fontweight="bold")

        # Row 1: DINOv3 Delta
        ax = fig.add_subplot(gs[1, ci])
        ax.imshow(sc_dino_del[kt] / d_scale_dino, cmap="inferno", vmin=0, vmax=1, interpolation="nearest", extent=[0, 320, 240, 0])
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel(row_titles[1], fontsize=9.0, fontweight="bold", color="#0f766e")

        # Row 2: SigLIP2 Delta
        ax = fig.add_subplot(gs[2, ci])
        ax.imshow(sc_sig_del[kt] / d_scale_sig, cmap="inferno", vmin=0, vmax=1, interpolation="nearest", extent=[0, 320, 240, 0])
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel(row_titles[2], fontsize=9.0, fontweight="bold", color="#b91c1c")

        # Row 3: DINOv3 Tracking
        ax = fig.add_subplot(gs[3, ci])
        ax.imshow(sc_dino_trk[kt], cmap="viridis", vmin=0.15, vmax=0.92, interpolation="nearest", extent=[0, 320, 240, 0])
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel(row_titles[3], fontsize=9.0, fontweight="bold", color="#0f766e")

        # Row 4: SigLIP2 Tracking
        ax = fig.add_subplot(gs[4, ci])
        ax.imshow(sc_sig_trk[kt], cmap="viridis", vmin=0.15, vmax=0.92, interpolation="nearest", extent=[0, 320, 240, 0])
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0:
            ax.set_ylabel(row_titles[4], fontsize=9.0, fontweight="bold", color="#b91c1c")

    # Right Column: [Top] arXiv:2611.15448 SIC Map of SigLIP2 | [Mid] Static-BG Leakage Over Time | [Bot] Tracking Contrast Over Time
    gs_r = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[:, 6], hspace=0.45)
    ax_sic = fig.add_subplot(gs_r[0])
    im_s = ax_sic.imshow(sic_sig_rgb, cmap="coolwarm", interpolation="nearest", extent=[0, 320, 240, 0])
    ax_sic.set_title(f"arXiv:2611.15448 SIC(SigLIP2)\n(Red = SITs; BG Flicker r={sic_bg_corr:.2f})", fontsize=9.5, fontweight="bold")
    ax_sic.set_xticks([]); ax_sic.set_yticks([])
    plt.colorbar(im_s, ax=ax_sic, fraction=0.046, pad=0.03)

    ax_lk = fig.add_subplot(gs_r[1])
    ax_lk.plot(times_s, leak_dino_t, color="#0d9488", lw=2.2, label=f"DINOv3 (Mean={np.nanmean(leak_dino_t):.2f})")
    ax_lk.plot(times_s, leak_sig_t, color="#dc2626", lw=2.2, linestyle="--", label=f"SigLIP2 (Mean={np.nanmean(leak_sig_t):.2f})")
    ax_lk.set_title("Static-BG Leakage Ratio (Lower = Better)\nStatic Desk Flicker / Moving Arm Response", fontsize=9.3, fontweight="bold")
    ax_lk.set_ylabel("BG / FG Ratio", fontsize=8.8); ax_lk.grid(True, alpha=0.3); ax_lk.legend(fontsize=7.8, loc="upper right")

    ax_tc = fig.add_subplot(gs_r[2])
    ax_tc.plot(times_s, trk_contrast_dino, color="#0d9488", lw=2.2, label=f"DINOv3 (Mean={np.mean(trk_contrast_dino):.2f})")
    ax_tc.plot(times_s, trk_contrast_sig, color="#dc2626", lw=2.2, linestyle="--", label=f"SigLIP2 (Mean={np.mean(trk_contrast_sig):.2f})")
    ax_tc.axvline(times_s[anchor_t_rgb], color="#22c55e", linestyle=":", lw=1.4, label="Anchor ★")
    ax_tc.set_title("Cross-Frame Tracking Contrast (Higher = Better)\nMax Sim on Moving Arm − Mean Static BG Sim", fontsize=9.3, fontweight="bold")
    ax_tc.set_xlabel("Episode Time [s]", fontsize=9.0); ax_tc.set_ylabel("FG − BG Cosine", fontsize=8.8)
    ax_tc.grid(True, alpha=0.3); ax_tc.legend(fontsize=7.6, loc="lower right")

    fig.savefig(OUT_DIR / "fig_dyn1_rgb_temporal_sic.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print("Saved fig_dyn1_rgb_temporal_sic.png")

    # ===================== PART B: TACTILE DYNAMICS (New GelSight Mini 15x20 & XenseWS 21x12) =====================
    gs_sp_del = compute_dynamic_delta(gs_sp, ref_idx=0)
    gs_dv_del = compute_dynamic_delta(gs_dv, ref_idx=0)
    gs_sg_del = compute_dynamic_delta(gs_sg, ref_idx=0)

    xs_sp_del = compute_dynamic_delta(xs_sp, ref_idx=0)
    xs_dv_del = compute_dynamic_delta(xs_dv, ref_idx=0)
    xs_sg_del = compute_dynamic_delta(xs_sg, ref_idx=0)

    # Peak contact frame anchor for tactile tracking!
    anchor_t_tac = int(np.argmax(gs_dep.max(axis=(1, 2)) + 0.04 * force_mag))
    gs_dep_grid = F.interpolate(torch.from_numpy(gs_dep).unsqueeze(1), size=(15, 20), mode="area").squeeze(1).numpy()
    xs_dep_grid = F.interpolate(torch.from_numpy(xs_dep).unsqueeze(1), size=(21, 12), mode="area").squeeze(1).numpy()

    seed_gs_ij = np.unravel_index(np.argmax(gs_dep_grid[anchor_t_tac]), (15, 20))
    seed_xs_ij = np.unravel_index(np.argmax(xs_dep_grid[anchor_t_tac]), (21, 12))
    gs_sp_trk = compute_cross_frame_tracking(gs_sp, anchor_t_tac, seed_gs_ij)
    gs_dv_trk = compute_cross_frame_tracking(gs_dv, anchor_t_tac, seed_gs_ij)
    gs_sg_trk = compute_cross_frame_tracking(gs_sg, anchor_t_tac, seed_gs_ij)
    xs_sp_trk = compute_cross_frame_tracking(xs_sp, anchor_t_tac, seed_xs_ij)
    xs_dv_trk = compute_cross_frame_tracking(xs_dv, anchor_t_tac, seed_xs_ij)

    # Compute Unpressed-Gel Leakage Ratio during active contact (depth < 0.05mm unpressed top/bottom vs depth > 0.6mm pressed barrel!)
    def tac_leakage_curves(del_list, dep_grid):
        curves = [[] for _ in del_list]
        for t in range(T):
            pressed = dep_grid[t] > 0.55
            unpressed = dep_grid[t] < 0.04
            if pressed.sum() >= 6 and unpressed.sum() >= 10:
                for idx_m, dl in enumerate(del_list):
                    curves[idx_m].append(float(dl[t][unpressed].mean() / (dl[t][pressed].mean() + 1e-6)))
            else:
                for idx_m in range(len(del_list)):
                    curves[idx_m].append(np.nan)
        return curves

    gs_lk_sp, gs_lk_dv, gs_lk_sg = tac_leakage_curves([gs_sp_del, gs_dv_del, gs_sg_del], gs_dep_grid)
    xs_lk_sp, xs_lk_dv, xs_lk_sg = tac_leakage_curves([xs_sp_del, xs_dv_del, xs_sg_del], xs_dep_grid)

    # Compute Tactile SIC (arXiv:2611.15448 Eq. 1 using Sparsh-DINO as tactile SSL reference!)
    sic_gs_dino = compute_sic_map(gs_dv, gs_sp, anchor_t_tac)
    sic_gs_sig = compute_sic_map(gs_sg, gs_sp, anchor_t_tac)
    sic_xs_dino = compute_sic_map(xs_dv, xs_sp, anchor_t_tac)
    sic_xs_sig = compute_sic_map(xs_sg, xs_sp, anchor_t_tac)

    # Render Video 2: Tactile Dynamics MP4 (Top = GelSight Mini, Bottom = XenseWS | Cols: Input, True Depth, Sparsh-DINO Δ, DINOv3 Δ, SigLIP2 Δ)
    print("Rendering video_dynamics_tactile_gs_xense.mp4 ...")
    gw_v, gh_v = 200, 150
    xw_v, xh_v = 136, 238
    cell_w = 204
    pad = 10
    vw2 = pad * 6 + cell_w * 5
    vh2 = 34 + (24 + gh_v) + pad + (24 + xh_v) + pad * 2

    def scale98(arr):
        pos = arr[arr > 1e-4]
        return float(np.percentile(pos, 98)) + 1e-6 if len(pos) > 10 else 1.0

    s_gs_sp, s_gs_dv, s_gs_sg = scale98(gs_sp_del), scale98(gs_dv_del), scale98(gs_sg_del)
    s_xs_sp, s_xs_dv, s_xs_sg = scale98(xs_sp_del), scale98(xs_dv_del), scale98(xs_sg_del)

    vid_tac_frames = []
    for t in range(T):
        canvas = Image.new("RGB", (vw2, vh2), (15, 23, 42))
        dr = ImageDraw.Draw(canvas)
        dr.text((pad, 8), f"Dynamic Tactile Response (t = {times_s[t]:.2f}s | Peak={gs_dep[t].max():.2f}mm | |F|={force_mag[t]:.1f}N)  —  Change from Rest ||x(t) - x(0)||", fill=(248, 250, 252))

        # Top row: GelSight Mini (160x120)
        yt = 34 + 22
        gs_tiles = [
            (resize_u8(gs_seq[t], (gw_v, gh_v)), "GelSight Mini RGB", (226, 232, 240)),
            (resize_u8(colormap_rgb(gs_dep[t] / 1.8, "magma"), (gw_v, gh_v)), "True Indentation [mm]", (251, 191, 36)),
            (resize_u8(colormap_rgb(gs_sp_del[t] / s_gs_sp, "inferno"), (gw_v, gh_v), nearest=True), "Sparsh-DINO Change", (94, 234, 212)),
            (resize_u8(colormap_rgb(gs_dv_del[t] / s_gs_dv, "inferno"), (gw_v, gh_v), nearest=True), "DINOv3 Change (2D)", (248, 113, 113)),
            (resize_u8(colormap_rgb(gs_sg_del[t] / s_gs_sg, "inferno"), (gw_v, gh_v), nearest=True), "SigLIP2 Change (VLM)", (216, 180, 254)),
        ]
        for ci, (im_c, lbl, col) in enumerate(gs_tiles):
            x0 = pad + ci * (cell_w + pad)
            dr.text((x0 + 4, yt - 18), lbl, fill=col)
            canvas.paste(im_c, (x0, yt))

        # Bottom row: XenseWS (120x210 portrait centered in cell_w)
        yb = yt + gh_v + pad + 22
        xs_tiles = [
            (resize_u8(xs_seq[t], (xw_v, xh_v)), "XenseWS RGB (220 Dots)", (226, 232, 240)),
            (resize_u8(colormap_rgb(xs_dep[t] / 1.8, "magma"), (xw_v, xh_v)), "True Indentation [mm]", (251, 191, 36)),
            (resize_u8(colormap_rgb(xs_sp_del[t] / s_xs_sp, "inferno"), (xw_v, xh_v), nearest=True), "Sparsh-DINO Change", (94, 234, 212)),
            (resize_u8(colormap_rgb(xs_dv_del[t] / s_xs_dv, "inferno"), (xw_v, xh_v), nearest=True), "DINOv3 Change (2D)", (248, 113, 113)),
            (resize_u8(colormap_rgb(xs_sg_del[t] / s_xs_sg, "inferno"), (xw_v, xh_v), nearest=True), "SigLIP2 Change (VLM)", (216, 180, 254)),
        ]
        for ci, (im_c, lbl, col) in enumerate(xs_tiles):
            x0 = pad + ci * (cell_w + pad)
            dr.text((x0 + 4, yb - 18), lbl, fill=col)
            canvas.paste(im_c, (x0 + (cell_w - xw_v) // 2, yb))

        vid_tac_frames.append(np.asarray(canvas))
    write_mp4(vid_tac_frames, OUT_DIR / "video_dynamics_tactile_gs_xense.mp4", fps=15.0)
    print("Saved video_dynamics_tactile_gs_xense.mp4")

    # Render Filmstrip 2: fig_dyn2_tactile_temporal_sic.png (5 key contact phases for GelSight Mini + XenseWS + Tactile SIC + Unpressed Leakage!)
    key_ts_tac = [12, 22, 42, anchor_t_tac, 78]  # Free Air, Initial Pinch, Steady Carry, Peak 35N Shroud Align, Released
    key_tac_lbls = [
        f"t={times_s[12]:.1f}s\nFree Air (0mm)",
        f"t={times_s[22]:.1f}s\nInitial Pinch",
        f"t={times_s[42]:.1f}s\nCarry XLR",
        f"t={times_s[anchor_t_tac]:.1f}s\nPeak 35N Dock ★",
        f"t={times_s[78]:.1f}s\nReleased (0mm)",
    ]

    fig = plt.figure(figsize=(19.4, 12.2), dpi=240, facecolor="white")
    gs = gridspec.GridSpec(6, 7, width_ratios=[1, 1, 1, 1, 1, 0.22, 1.50], height_ratios=[1, 1, 1, 1, 1.35, 1.35], wspace=0.12, hspace=0.38)
    fig.suptitle(
        "Dynamic Process Analysis II (Calibrated GelSight Mini & XenseWS): Contact Response ||x(t) − x(0)|| & Unpressed-Pad Leakage",
        fontsize=13.6, fontweight="bold", y=0.982, color="#0f172a"
    )

    t_row_lbls = [
        "GelSight Mini\nInput + Depth",
        "GS: Sparsh-DINO\nChange from Rest\n(Razor-Sharp Band)",
        "GS: DINOv3 (2D)\nChange from Rest\n(Marker Noise)",
        "GS: SigLIP2 (VLM)\nChange from Rest\n(Full-Pad Leakage!)",
        "XenseWS (220 Dots)\nSparsh-DINO Change",
        "XenseWS (220 Dots)\nSigLIP2 Change\n(Full-Pad Leakage!)",
    ]
    for ci, (kt, kl) in enumerate(zip(key_ts_tac, key_tac_lbls)):
        # Row 0: GelSight RGB
        ax = fig.add_subplot(gs[0, ci])
        ax.imshow(gs_seq[kt])
        ax.set_title(kl, fontsize=9.6, fontweight="bold", color="#0f766e" if kt == anchor_t_tac else "#0f172a")
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0: ax.set_ylabel(t_row_lbls[0], fontsize=8.8, fontweight="bold")

        # Row 1: GS Sparsh-DINO Change
        ax = fig.add_subplot(gs[1, ci])
        ax.imshow(gs_sp_del[kt] / s_gs_sp, cmap="inferno", vmin=0, vmax=1, interpolation="nearest", extent=[0, 160, 120, 0])
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0: ax.set_ylabel(t_row_lbls[1], fontsize=8.8, fontweight="bold", color="#0f766e")

        # Row 2: GS DINOv3 Change
        ax = fig.add_subplot(gs[2, ci])
        ax.imshow(gs_dv_del[kt] / s_gs_dv, cmap="inferno", vmin=0, vmax=1, interpolation="nearest", extent=[0, 160, 120, 0])
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0: ax.set_ylabel(t_row_lbls[2], fontsize=8.8, fontweight="bold", color="#b91c1c")

        # Row 3: GS SigLIP2 Change
        ax = fig.add_subplot(gs[3, ci])
        ax.imshow(gs_sg_del[kt] / s_gs_sg, cmap="inferno", vmin=0, vmax=1, interpolation="nearest", extent=[0, 160, 120, 0])
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0: ax.set_ylabel(t_row_lbls[3], fontsize=8.8, fontweight="bold", color="#7e22ce")

        # Row 4: XenseWS Sparsh-DINO Change (4:7 portrait!)
        ax = fig.add_subplot(gs[4, ci])
        ax.imshow(xs_sp_del[kt] / s_xs_sp, cmap="inferno", vmin=0, vmax=1, interpolation="nearest", extent=[0, 120, 210, 0], aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0: ax.set_ylabel(t_row_lbls[4], fontsize=8.8, fontweight="bold", color="#0f766e")

        # Row 5: XenseWS SigLIP2 Change (4:7 portrait!)
        ax = fig.add_subplot(gs[5, ci])
        ax.imshow(xs_sg_del[kt] / s_xs_sg, cmap="inferno", vmin=0, vmax=1, interpolation="nearest", extent=[0, 120, 210, 0], aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        if ci == 0: ax.set_ylabel(t_row_lbls[5], fontsize=8.8, fontweight="bold", color="#7e22ce")

    # Right column: Tactile SIC summary bar + Unpressed-Gel Leakage over time (GelSight & XenseWS)!
    gs_tr = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[:, 6], hspace=0.48)
    ax_tsic = fig.add_subplot(gs_tr[0])
    im_ts = ax_tsic.imshow(sic_gs_sig, cmap="coolwarm", interpolation="nearest", extent=[0, 160, 120, 0])
    ax_tsic.set_title(f"Tactile SIC(SigLIP2 vs Sparsh-DINO)\nMean SIC: DINOv3={sic_gs_dino.mean():.3f} | SigLIP2={sic_gs_sig.mean():.3f}", fontsize=9.1, fontweight="bold")
    ax_tsic.set_xticks([]); ax_tsic.set_yticks([])
    plt.colorbar(im_ts, ax=ax_tsic, fraction=0.046, pad=0.03)

    ax_glk = fig.add_subplot(gs_tr[1])
    ax_glk.plot(times_s, gs_lk_sp, color="#0d9488", lw=2.2, label=f"Sparsh-DINO ({np.nanmean(gs_lk_sp):.2f})")
    ax_glk.plot(times_s, gs_lk_dv, color="#dc2626", lw=2.0, linestyle="-.", label=f"DINOv3 ({np.nanmean(gs_lk_dv):.2f})")
    ax_glk.plot(times_s, gs_lk_sg, color="#9333ea", lw=2.0, linestyle="--", label=f"SigLIP2 ({np.nanmean(gs_lk_sg):.2f})")
    ax_glk.set_title("GelSight Mini: Unpressed-Gel Leakage Ratio\n(Unpressed Top/Bot Change / Pressed Band Change)", fontsize=9.1, fontweight="bold")
    ax_glk.set_ylabel("Leakage (Lower=Better)", fontsize=8.5); ax_glk.grid(True, alpha=0.3); ax_glk.legend(fontsize=7.6, loc="upper right")

    ax_xlk = fig.add_subplot(gs_tr[2])
    ax_xlk.plot(times_s, xs_lk_sp, color="#0d9488", lw=2.2, label=f"Sparsh-DINO ({np.nanmean(xs_lk_sp):.2f})")
    ax_xlk.plot(times_s, xs_lk_dv, color="#dc2626", lw=2.0, linestyle="-.", label=f"DINOv3 ({np.nanmean(xs_lk_dv):.2f})")
    ax_xlk.plot(times_s, xs_lk_sg, color="#9333ea", lw=2.0, linestyle="--", label=f"SigLIP2 ({np.nanmean(xs_lk_sg):.2f})")
    ax_xlk.set_title("OpenViTac XenseWS: Unpressed-Gel Leakage Ratio\n(Unpressed Side Change / Pressed Ridge Change)", fontsize=9.1, fontweight="bold")
    ax_xlk.set_xlabel("Episode Time [s]", fontsize=9.0); ax_xlk.set_ylabel("Leakage (Lower=Better)", fontsize=8.5)
    ax_xlk.grid(True, alpha=0.3); ax_xlk.legend(fontsize=7.6, loc="upper right")

    fig.savefig(OUT_DIR / "fig_dyn2_tactile_temporal_sic.png", bbox_inches="tight", dpi=240)
    plt.close(fig)
    print("Saved fig_dyn2_tactile_temporal_sic.png")

    dyn_summary = {
        "rgb_bg_leakage_mean": {"dinov3": float(np.nanmean(leak_dino_t)), "siglip2": float(np.nanmean(leak_sig_t))},
        "rgb_tracking_contrast_mean": {"dinov3": float(np.mean(trk_contrast_dino)), "siglip2": float(np.mean(trk_contrast_sig))},
        "rgb_sic_vs_bg_flicker_corr": sic_bg_corr,
        "gelsight_unpressed_leakage_mean": {
            "sparsh_dino": float(np.nanmean(gs_lk_sp)),
            "dinov3": float(np.nanmean(gs_lk_dv)),
            "siglip2": float(np.nanmean(gs_lk_sg)),
        },
        "xense_unpressed_leakage_mean": {
            "sparsh_dino": float(np.nanmean(xs_lk_sp)),
            "dinov3": float(np.nanmean(xs_lk_dv)),
            "siglip2": float(np.nanmean(xs_lk_sg)),
        },
        "tactile_mean_sic_vs_sparsh": {
            "gs_dinov3": float(sic_gs_dino.mean()), "gs_siglip2": float(sic_gs_sig.mean()),
            "xs_dinov3": float(sic_xs_dino.mean()), "xs_siglip2": float(sic_xs_sig.mean()),
        },
    }
    (OUT_DIR / "summary_temporal_dynamics_sic.json").write_text(json.dumps(dyn_summary, indent=2))
    print("DYNAMIC_SUMMARY:", json.dumps(dyn_summary, indent=2))
    print("TEMPORAL_DYNAMICS_SIC_COMPLETE")


if __name__ == "__main__":
    main()
