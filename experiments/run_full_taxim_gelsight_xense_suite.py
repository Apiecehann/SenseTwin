"""Full Single-Modality SVD + Cross-Sensor / Multimodal Complementarity Suite
using the newly calibrated GPU-Taxim GelSight Mini (160x120, 7x9 markers) AND
OpenViTac XenseWS (120x210 portrait, OG000846/OG001512, 20x11=220 physical markers).
"""
import json
import os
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
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import CLIPVisionConfig, CLIPVisionModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hardware.sensors.tactile_viz import render_gelsight_panel
from experiments.osl_part1_single_modality import AnyTouchViT, TimmViTGrid, load_sparsh

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HUB = (Path(__file__).resolve().parents[1] / "models/huggingface/hub")
H5_PATH = (Path(__file__).resolve().parents[1] / "outputs/omni01_scarlett_xlr_8demos/dataset/omni01_scarlett_xlr_taxim.h5")
OUT_DIR = (Path(__file__).resolve().parents[1] / "outputs/modality_svd_omni01")
CACHE_PATH = OUT_DIR / "cached_multimodal_embeddings.npz"


# ===================== 2. SVD, Ridge, CKA, mNN, CCA, AJIVE Primitives =====================

def eig_svd(X: torch.Tensor):
    mean_vec = X.mean(dim=0, keepdim=True)
    Xc = X - mean_vec
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    eigvals = torch.clamp(eigvals.flip(0), min=0.0)
    V = eigvecs.flip(1).to(torch.float32)
    svals = torch.sqrt(eigvals).cpu().numpy()
    p = svals / (svals.sum() + 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    top5_var = float((eigvals[:5].sum() / (eigvals.sum() + 1e-12)).item() * 100.0)
    return mean_vec.squeeze(0), V, svals, eff_rank, top5_var


def ridge_r2_vec(X_src: torch.Tensor, Y_true: torch.Tensor, split_idx: int, lam: float = 12.0) -> float:
    if Y_true.ndim == 1:
        Y_true = Y_true.unsqueeze(1)
    Z = torch.cat([X_src, torch.ones(X_src.shape[0], 1, device=X_src.device)], dim=1)
    Z_tr, Z_te = Z[:split_idx], Z[split_idx:]
    Y_tr, Y_te = Y_true[:split_idx], Y_true[split_idx:]
    reg = lam * torch.eye(Z.shape[1], device=Z.device)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ Y_tr)
    pred = Z_te @ W
    ss_res = ((Y_te - pred) ** 2).sum()
    ss_tot = ((Y_te - Y_te.mean(dim=0, keepdim=True)) ** 2).sum() + 1e-8
    return float(torch.clamp(1.0 - ss_res / ss_tot, 0.0, 1.0).item())


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    Xc = Xc / (torch.linalg.norm(Xc) + 1e-8)
    Yc = Yc / (torch.linalg.norm(Yc) + 1e-8)
    hsic_xy = torch.linalg.norm(Yc.T @ Xc, ord="fro") ** 2
    hsic_xx = torch.linalg.norm(Xc.T @ Xc, ord="fro")
    hsic_yy = torch.linalg.norm(Yc.T @ Yc, ord="fro")
    return float((hsic_xy / (hsic_xx * hsic_yy + 1e-12)).item())


def mutual_knn(X: torch.Tensor, Y: torch.Tensor, k: int = 15) -> float:
    Xn = F.normalize(X - X.mean(dim=0, keepdim=True), dim=-1)
    Yn = F.normalize(Y - Y.mean(dim=0, keepdim=True), dim=-1)
    sx = Xn @ Xn.T
    sy = Yn @ Yn.T
    N = sx.shape[0]
    diag = torch.arange(N, device=X.device)
    sx[diag, diag] = -1e9
    sy[diag, diag] = -1e9
    nx = torch.topk(sx, k=k, dim=-1).indices
    ny = torch.topk(sy, k=k, dim=-1).indices
    mx = torch.zeros((N, N), dtype=torch.bool, device=X.device).scatter_(1, nx, True)
    my = torch.zeros((N, N), dtype=torch.bool, device=X.device).scatter_(1, ny, True)
    return float((mx & my).sum(dim=-1).float().mean().item() / float(k))


def top_pcs(X: torch.Tensor, k: int = 24) -> torch.Tensor:
    Xc = X - X.mean(dim=0, keepdim=True)
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    _, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    V = eigvecs.flip(1)[:, : min(k, Xc.shape[1])].to(torch.float32)
    return Xc @ V


def cca_shared_unique(X_all: torch.Tensor, Y_all: torch.Tensor, n_shared: int = 4, reg_eps: float = 2e-2):
    mx = X_all.mean(dim=0, keepdim=True)
    my = Y_all.mean(dim=0, keepdim=True)
    Xc = (X_all - mx).to(torch.float64)
    Yc = (Y_all - my).to(torch.float64)
    M = float(max(1, Xc.shape[0] - 1))
    Sxx = (Xc.T @ Xc) / M
    Syy = (Yc.T @ Yc) / M
    Sxy = (Xc.T @ Yc) / M
    ex, vx = torch.linalg.eigh(Sxx)
    ey, vy = torch.linalg.eigh(Syy)
    Sxx_is = vx @ torch.diag(1.0 / torch.sqrt(torch.clamp(ex, min=0.0) + reg_eps * float(ex.max().item()))) @ vx.T
    Syy_is = vy @ torch.diag(1.0 / torch.sqrt(torch.clamp(ey, min=0.0) + reg_eps * float(ey.max().item()))) @ vy.T
    P, rhos, Qt = torch.linalg.svd(Sxx_is @ Sxy @ Syy_is, full_matrices=False)
    Wx_sh = (Sxx_is @ P[:, :n_shared]).to(torch.float32)
    Wy_sh = (Syy_is @ Qt.T[:, :n_shared]).to(torch.float32)
    Zx = Xc.to(torch.float32) @ Wx_sh
    Zy = Yc.to(torch.float32) @ Wy_sh
    Qx, _ = torch.linalg.qr(Zx, mode="reduced")
    Qy, _ = torch.linalg.qr(Zy, mode="reduced")
    X_res = Xc.to(torch.float32) - Qx @ (Qx.T @ Xc.to(torch.float32))
    Y_res = Yc.to(torch.float32) - Qy @ (Qy.T @ Yc.to(torch.float32))
    _, Vx_u, _, _, _ = eig_svd(X_res)
    _, Vy_u, _, _, _ = eig_svd(Y_res)
    return {
        "mx": mx.squeeze(0), "my": my.squeeze(0),
        "Wx_sh": Wx_sh, "Wy_sh": Wy_sh, "rhos": rhos[:n_shared].cpu().numpy(),
        "Vx_uniq": Vx_u[:, :8], "Vy_uniq": Vy_u[:, :8],
        "X_sh_scores": Zx, "X_un_scores": X_res @ Vx_u[:, :8], "Y_un_scores": Y_res @ Vy_u[:, :8],
    }


def detrend_clock(Y: torch.Tensor, step_ids: np.ndarray, split_idx: int, alpha: float) -> torch.Tensor:
    if Y.ndim == 1:
        Y = Y.unsqueeze(1)
    Y_out = Y.clone()
    tr_steps = step_ids[:split_idx]
    for s in np.unique(step_ids):
        m_tr = (tr_steps == s)
        if m_tr.any():
            mu_s = Y[:split_idx][torch.from_numpy(m_tr).to(Y.device)].mean(dim=0, keepdim=True)
            m_all = torch.from_numpy(step_ids == s).to(Y.device)
            Y_out[m_all] = Y_out[m_all] - alpha * mu_s
    return Y_out


def pool_spatial_frame(grid_4d: np.ndarray) -> np.ndarray:
    return np.concatenate([grid_4d.mean(axis=(1, 2)), grid_4d.std(axis=(1, 2))], axis=-1).astype(np.float32)


def main():
    d = dict(np.load(CACHE_PATH, allow_pickle=True))
    ep_ids = d["ep_ids"]
    step_ids = d["step_ids"]
    split_sync = int(d["split_sync"])
    best_sync_idx = int(d["best_sync_idx"])
    best_ep_idx = int(d["best_ep_idx"])
    best_step = int(d["best_step"])
    jf_arr = d["jf_arr"]
    N_sync = len(ep_ids)
    n_eps = int(ep_ids.max()) + 1
    train_ep_cut = max(1, int(round(0.75 * n_eps)))

    # 1. Load synchronized calibrated GelSight Mini (120x160) & XenseWS (210x120) streams from upgraded HDF5
    gs_cur, gs_prev, gs_bg, gs_dep = [], [], [], []
    xs_cur, xs_prev, xs_bg, xs_dep = [], [], [], []

    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted([k for k in f.keys() if k.startswith("episode_")])
        # Re-save ep0 panels at exact peak contact step (step=112)!
        ep0 = f[ep_names[best_ep_idx]]
        f_pk = float(np.linalg.norm(ep0["observation.sensors/force:jaw_6d/values"][best_step, :3]))
        gl = ep0["observation.sensors/tactile:pad_left/values"][best_step]
        gr = ep0["observation.sensors/tactile:pad_right/values"][best_step]
        gdl = ep0["observation.sensors/tactile_depth:pad_left/values"][best_step, ..., 0]
        gdr = ep0["observation.sensors/tactile_depth:pad_right/values"][best_step, ..., 0]
        render_gelsight_panel(
            gl, gdl, gr, gdr,
            left_area_mm2=float((gdl * 1000.0 > 0.08).mean() * 25.25 * 20.75),
            right_area_mm2=float((gdr * 1000.0 > 0.08).mean() * 25.25 * 20.75),
            force_n=f_pk, sensor_label="GelSight Mini",
            out_path=OUT_DIR / "ep0_gelsight_mini_panel.png", tile_w=240, tile_h=180,
        )
        xl = ep0["observation.sensors/xense:pad_left/values"][best_step]
        xr = ep0["observation.sensors/xense:pad_right/values"][best_step]
        xdl = ep0["observation.sensors/xense_depth:pad_left/values"][best_step, ..., 0]
        xdr = ep0["observation.sensors/xense_depth:pad_right/values"][best_step, ..., 0]
        render_gelsight_panel(
            xl, xdl, xr, xdr,
            left_area_mm2=float((xdl * 1000.0 > 0.08).mean() * 16.42 * 27.84),
            right_area_mm2=float((xdr * 1000.0 > 0.08).mean() * 16.42 * 27.84),
            force_n=f_pk, sensor_label="XenseWS",
            out_path=OUT_DIR / "ep0_xense_ws_panel.png", tile_w=168, tile_h=294,
        )

        ep_mem = {}
        for ek in ep_names:
            g = f[ek]
            ep_mem[ek] = (
                g["observation.sensors/tactile:pad_left/values"][:],
                g["observation.sensors/tactile_depth:pad_left/values"][..., 0],
                g["observation.sensors/xense:pad_left/values"][:],
                g["observation.sensors/xense_depth:pad_left/values"][..., 0],
            )
        for idx in range(N_sync):
            ek = ep_names[int(ep_ids[idx])]
            t = int(step_ids[idx])
            g_rgb, g_d, x_rgb, x_d = ep_mem[ek]
            gs_cur.append(g_rgb[t]); gs_prev.append(g_rgb[max(0, t - 5)]); gs_bg.append(g_rgb[0]); gs_dep.append(g_d[t])
            xs_cur.append(x_rgb[t]); xs_prev.append(x_rgb[max(0, t - 5)]); xs_bg.append(x_rgb[0]); xs_dep.append(x_d[t])

    gs_cur, gs_prev, gs_bg, gs_dep = map(np.stack, (gs_cur, gs_prev, gs_bg, gs_dep))
    xs_cur, xs_prev, xs_bg, xs_dep = map(np.stack, (xs_cur, xs_prev, xs_bg, xs_dep))
    active_tac_mask = (gs_dep.max(axis=(1, 2)) * 1000.0 > 0.08) | (np.linalg.norm(jf_arr[:, :3], axis=1) > 0.5)

    # 2. Extract frozen tokens on BOTH GelSight Mini (4:3) and XenseWS (4:7 portrait)!
    print("Loading 5 tactile/vision foundation encoders...")
    dinov3 = TimmViTGrid("vit_base_patch16_dinov3.lvd1689m").to(DEVICE).eval()
    siglip2 = TimmViTGrid("vit_base_patch16_siglip_224.v2_webli").to(DEVICE).eval()
    sparsh_dino = load_sparsh("dino")
    sparsh_mae = load_sparsh("mae")
    anytouch = AnyTouchViT(next((HUB / "models--sxx1012--anytouchcheckpoint").rglob("checkpoint.pth"))).to(DEVICE).eval()

    @torch.no_grad()
    def extract_sensor_suite(cur_u8, prev_u8, bg_u8, vit_hw: tuple[int, int], sensor_id: int = 0):
        gh_v, gw_v = vit_hw[0] // 16, vit_hw[1] // 16
        cm = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEVICE).view(1, 3, 1, 1)
        cs = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEVICE).view(1, 3, 1, 1)
        o_sd, o_sm, o_at, o_dv, o_sg = [], [], [], [], []
        for i in range(0, N_sync, 64):
            c = torch.from_numpy(cur_u8[i:i+64]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            p = torch.from_numpy(prev_u8[i:i+64]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            b = torch.from_numpy(bg_u8[i:i+64]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            x6 = torch.cat([torch.clamp((c - b) + 0.5, 0.0, 1.0), torch.clamp((p - b) + 0.5, 0.0, 1.0)], dim=1)
            x6_in = (F.interpolate(x6, size=vit_hw, mode="bilinear", align_corners=False) - 0.5) / 0.25
            c_vit = F.interpolate(c, size=vit_hw, mode="bilinear", align_corners=False)
            c_224 = F.interpolate(c, size=(224, 224), mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o_sd.append(sparsh_dino.forward_spatial(x6_in).float().cpu().numpy())
                o_sm.append(sparsh_mae.forward_spatial(x6_in).float().cpu().numpy())
                o_at.append(anytouch.forward_spatial((c_224 - cm) / cs, sensor_id=sensor_id).float().cpu().numpy())
                o_dv.append(dinov3.forward_grid(c_vit, gh_v, gw_v).float().cpu().numpy())
                o_sg.append(siglip2.forward_grid(c_vit, gh_v, gw_v).float().cpu().numpy())
        return map(lambda lst: np.concatenate(lst, axis=0), (o_sd, o_sm, o_at, o_dv, o_sg))

    # GelSight Mini (4:3 landscape -> 192x256 => 12x16 exact 3:4 aspect grid!)
    print("Extracting tokens for Calibrated GelSight Mini (192x256 -> 12x16 grid)...")
    gs_sdino, gs_smae, gs_any, gs_dino, gs_sig = extract_sensor_suite(gs_cur, gs_prev, gs_bg, (192, 256), sensor_id=0)

    # OpenViTac XenseWS (4:7 portrait -> 288x160 => 18x10 exact portrait grid!)
    print("Extracting tokens for Calibrated OpenViTac XenseWS (288x160 -> 18x10 grid)...")
    xs_sdino, xs_smae, xs_any, xs_dino, xs_sig = extract_sensor_suite(xs_cur, xs_prev, xs_bg, (288, 160), sensor_id=1)

    # Update cache with both calibrated sensors!
    d["z_tac_sparsh_dino"] = pool_spatial_frame(gs_sdino)
    d["z_tac_sparsh_mae"] = pool_spatial_frame(gs_smae)
    d["z_tac_anytouch"] = pool_spatial_frame(gs_any)
    d["z_tac_dinov3"] = pool_spatial_frame(gs_dino)
    d["z_tac_siglip2"] = pool_spatial_frame(gs_sig)
    d["z_xense_sparsh_dino"] = pool_spatial_frame(xs_sdino)
    d["z_xense_sparsh_mae"] = pool_spatial_frame(xs_smae)
    d["z_xense_anytouch"] = pool_spatial_frame(xs_any)
    d["z_xense_dinov3"] = pool_spatial_frame(xs_dino)
    d["z_xense_siglip2"] = pool_spatial_frame(xs_sig)
    np.savez(CACHE_PATH, **d)

    # ===================== 3. Render Single-Modality Tactile SVD Figures (Fig 2A GelSight + Fig 2B XenseWS) =====================
    tac_idx_sub = np.where(active_tac_mask)[0]
    split_tac_sub = int(np.searchsorted(ep_ids[tac_idx_sub], train_ep_cut))

    def render_tactile_svd_figure(
        sensor_title: str, short_tag: str, cur_u8: np.ndarray, bg_u8: np.ndarray, dep_m: np.ndarray,
        rows_spec: list[tuple[str, np.ndarray]], marker_desc: str, out_png: Path, portrait: bool = False
    ) -> dict:
        pad_h, pad_w = cur_u8.shape[1], cur_u8.shape[2]
        fig_w, fig_h = (17.2, 12.6) if portrait else (18.6, 11.2)
        fig = plt.figure(figsize=(fig_w, fig_h), dpi=260, facecolor="white")
        gs = gridspec.GridSpec(
            5, 9,
            width_ratios=[1.35 if portrait else 1.48, 0.10, 1, 1, 1, 1, 1, 0.44, 1.48],
            wspace=0.14, hspace=0.38,
        )
        fig.suptitle(
            f"Observation Scaling Law — Single-Modality II ({short_tag}): {sensor_title} Subspace  (OpenViTac Tactile vs. 2D Vision)",
            fontsize=13.8, fontweight="bold", y=0.978, color="#0f172a"
        )

        ax_tr = fig.add_subplot(gs[0:2, 0])
        ax_tr.imshow(cur_u8[best_sync_idx])
        ax_tr.set_title(f"{short_tag} RGB Input\n({pad_w}×{pad_h} · {marker_desc} · t={best_step})", fontsize=9.6, fontweight="bold")
        ax_tr.axis("off")

        dv = np.clip((cur_u8[best_sync_idx].astype(np.float32) - bg_u8[best_sync_idx].astype(np.float32)) * 3.5 + 128, 0, 255).astype(np.uint8)
        ax_td = fig.add_subplot(gs[2:3, 0])
        ax_td.imshow(dv)
        ax_td.set_title("Photometric Diff ΔI = I_t − I_0\n(3.5× Contrast Enhanced)", fontsize=9.3, fontweight="bold")
        ax_td.axis("off")

        ax_tg = fig.add_subplot(gs[3:5, 0])
        gmm = dep_m[best_sync_idx] * 1000.0
        im_g = ax_tg.imshow(gmm, cmap="magma")
        ax_tg.set_title(f"Ground-Truth Indentation\n(Peak {gmm.max():.2f} mm · |F|={np.linalg.norm(jf_arr[best_sync_idx,:3]):.1f} N)", fontsize=9.3, fontweight="bold", color="#9a3412")
        ax_tg.axis("off")
        plt.colorbar(im_g, ax=ax_tg, fraction=0.046, pad=0.03, label="mm")

        stats_out = {}
        for r_i, (label, toks) in enumerate(rows_spec):
            sub_toks = toks[tac_idx_sub]
            gh, gw, D = sub_toks.shape[1], sub_toks.shape[2], sub_toks.shape[3]
            X_sub = torch.from_numpy(sub_toks.reshape(-1, D)).to(DEVICE)
            mv, V, sv, er, t5 = eig_svd(X_sub)
            dm = F.interpolate(torch.from_numpy(dep_m[tac_idx_sub]).unsqueeze(1).to(DEVICE), size=(gh, gw), mode="area").permute(0, 2, 3, 1).reshape(-1, 1) * 1000.0
            d_r2 = ridge_r2_vec((X_sub - mv) @ V[:, :64], dm, split_tac_sub * gh * gw, lam=10.0)

            tf_c = torch.from_numpy(sub_toks).to(DEVICE) - mv.view(1, 1, 1, D)
            zf = torch.cat([tf_c.mean(dim=(1, 2)) @ V[:, :32], tf_c.amax(dim=(1, 2)) @ V[:, :32]], dim=1)
            f_r2 = ridge_r2_vec(zf, torch.from_numpy(jf_arr[tac_idx_sub, :3]).to(DEVICE), split_tac_sub, lam=10.0)

            stats_out[label] = {"grid": [gh, gw], "dim": D, "eff_rank": er, "depth_r2": d_r2, "force_r2": f_r2, "svals": sv[:32].tolist()}
            proj = ((torch.from_numpy(toks[best_sync_idx]).to(DEVICE) - mv.view(1, 1, D)) @ V[:, :5]).cpu().numpy()
            pk_ij = np.unravel_index(np.argmax(F.interpolate(torch.from_numpy(gmm[None, None]), size=(gh, gw), mode="area")[0, 0].numpy()), (gh, gw))
            for k in range(5):
                if proj[pk_ij[0], pk_ij[1], k] < 0:
                    proj[:, :, k] *= -1.0
            tcol = "#0f766e" if r_i < 3 else "#b91c1c"
            for c_i in range(5):
                ax = fig.add_subplot(gs[r_i, c_i + 2])
                vm = np.percentile(np.abs(proj[:, :, c_i]), 97) + 1e-6
                # Render with exact physical sensor pad proportions via extent!
                ax.imshow(proj[:, :, c_i], cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest", extent=[0, pad_w, pad_h, 0], aspect="equal")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(0.8)
                if c_i == 2:
                    ax.set_title(f"{label} ({gw}×{gh}, d={D})  [Depth R²={d_r2:.2f} | Force R²={f_r2:.2f}]", fontsize=9.6, fontweight="bold", pad=5, color=tcol)
                if r_i == 4:
                    ax.set_xlabel(f"⟨x − x̄, v_{c_i+1}⟩", fontsize=9.8, labelpad=4)

        gs_rt = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 8], hspace=0.42)
        ax_bt = fig.add_subplot(gs_rt[0])
        s_names = ["Sparsh-DINO", "Sparsh-MAE", "AnyTouch", "DINOv3 (2D)", "SigLIP2 (VLM)"]
        yt = np.arange(5)
        ax_bt.barh(yt - 0.17, [max(0, stats_out[r[0]]["depth_r2"]) for r in rows_spec], height=0.32, color="#0ea5e9", label="3D Indentation R²")
        ax_bt.barh(yt + 0.17, [max(0, stats_out[r[0]]["force_r2"]) for r in rows_spec], height=0.32, color="#f97316", label="3D Jaw Force R²")
        ax_bt.set_yticks(yt); ax_bt.set_yticklabels(s_names, fontsize=8.8); ax_bt.invert_yaxis()
        ax_bt.set_xlim(0, 1.04); ax_bt.set_xlabel("Held-out Linear Probe R²", fontsize=9); ax_bt.set_title(f"{short_tag} Physical Grounding", fontsize=10, fontweight="bold")
        ax_bt.grid(axis="x", alpha=0.3); ax_bt.legend(loc="lower right", fontsize=7.8)

        ax_st = fig.add_subplot(gs_rt[1])
        cols_t = ["#0d9488", "#14b8a6", "#0284c7", "#dc2626", "#9333ea"]
        for idx_l, (label, _) in enumerate(rows_spec):
            sv = np.array(stats_out[label]["svals"]); sv = sv / sv[0]
            ax_st.plot(np.arange(1, len(sv) + 1), sv, "-" if idx_l < 3 else "--", lw=1.8, color=cols_t[idx_l], label=s_names[idx_l])
        ax_st.set_yscale("log"); ax_st.set_xlabel("Singular Index k", fontsize=9); ax_st.set_ylabel("σ_k / σ_1", fontsize=9)
        ax_st.set_title(f"{short_tag} Singular Spectrum", fontsize=10, fontweight="bold"); ax_st.grid(True, alpha=0.3); ax_st.legend(fontsize=7.5)

        fig.savefig(out_png, bbox_inches="tight", dpi=260)
        plt.close(fig)
        print(f"Saved {out_png.name}")
        return stats_out

    stats_gs = render_tactile_svd_figure(
        "Calibrated GPU-Taxim GelSight Mini", "GelSight Mini",
        gs_cur, gs_bg, gs_dep,
        [("Sparsh-DINO (Tactile SSL)", gs_sdino), ("Sparsh-MAE (Tactile MAE)", gs_smae),
         ("AnyTouch (Multi-Tactile ViT)", gs_any), ("DINOv3 (Generic 2D Vision)", gs_dino),
         ("SigLIP2 (Generic VLM Vision)", gs_sig)],
        "9×7 Markers", OUT_DIR / "fig2_gelsight_tactile_svd.png", portrait=False,
    )

    stats_xs = render_tactile_svd_figure(
        "Calibrated OpenViTac XenseWS (OG000846)", "XenseWS",
        xs_cur, xs_bg, xs_dep,
        [("Sparsh-DINO (Tactile SSL)", xs_sdino), ("Sparsh-MAE (Tactile MAE)", xs_smae),
         ("AnyTouch (Multi-Tactile ViT)", xs_any), ("DINOv3 (Generic 2D Vision)", xs_dino),
         ("SigLIP2 (Generic VLM Vision)", xs_sig)],
        "20×11=220 Markers", OUT_DIR / "fig2b_xense_ws_tactile_svd.png", portrait=True,
    )

    sp1_path = OUT_DIR / "summary_part1_single_modality.json"
    sp1 = json.loads(sp1_path.read_text())
    sp1["tactile_gelsight_mini"] = stats_gs
    sp1["tactile_xense_ws"] = stats_xs
    sp1["tactile"] = stats_gs
    sp1_path.write_text(json.dumps(sp1, indent=2))

    # ===================== 4. FIG 5: 14x14 Cross-Encoder & Cross-Sensor (GelSight <-> XenseWS) CKA & mNN =====================
    print("Rendering Fig 5 (14x14 Cross-Encoder & Cross-Sensor CKA + Mutual k-NN)...")
    def zt(k):
        return torch.from_numpy(d[k]).to(DEVICE, dtype=torch.float32)

    streams = [
        ("Scene·DINOv3", zt("z_scene_dinov3")),
        ("Wrist·DINOv3", zt("z_wrist_dinov3")),
        ("Scene·SigLIP2", zt("z_scene_siglip2")),
        ("Wrist·SigLIP2", zt("z_wrist_siglip2")),
        ("3D·Point-MAE", zt("z_pc_pointmae")),
        ("3D·Uni3D-S", zt("z_pc_uni3d")),
        ("GS·SparshDINO", zt("z_tac_sparsh_dino")),
        ("GS·SparshMAE", zt("z_tac_sparsh_mae")),
        ("GS·AnyTouch", zt("z_tac_anytouch")),
        ("Xense·SparshDINO", zt("z_xense_sparsh_dino")),
        ("Xense·SparshMAE", zt("z_xense_sparsh_mae")),
        ("Xense·AnyTouch", zt("z_xense_anytouch")),
        ("Aud·AST", zt("z_aud_ast")),
        ("Aud·Whisper", zt("z_aud_whisper")),
    ]
    names_14 = [s[0] for s in streams]
    M_enc = len(streams)
    cka_mat = np.zeros((M_enc, M_enc), dtype=np.float32)
    mnn_mat = np.zeros((M_enc, M_enc), dtype=np.float32)
    for i in range(M_enc):
        for j in range(M_enc):
            cka_mat[i, j] = 1.0 if i == j else linear_cka(streams[i][1], streams[j][1])
            mnn_mat[i, j] = 1.0 if i == j else mutual_knn(streams[i][1], streams[j][1], k=15)

    # Cross-Sensor Tactile Alignment: GelSight Mini <-> XenseWS under Sparsh vs DINOv3 vs SigLIP2!
    ks = [5, 10, 15, 25, 40, 60, 90, 120]
    pair_specs = [
        ("Cross-Sensor Tactile: GS·SparshDINO ↔ Xense·SparshDINO", zt("z_tac_sparsh_dino"), zt("z_xense_sparsh_dino"), "#0d9488", "-"),
        ("Intra-Xense SSL: Xense·SparshDINO ↔ Xense·SparshMAE", zt("z_xense_sparsh_dino"), zt("z_xense_sparsh_mae"), "#14b8a6", "--"),
        ("Cross-Sensor Vision: GS·DINOv3 ↔ Xense·DINOv3", zt("z_tac_dinov3"), zt("z_xense_dinov3"), "#dc2626", "-."),
        ("Cross-Sensor VLM: GS·SigLIP2 ↔ Xense·SigLIP2", zt("z_tac_siglip2"), zt("z_xense_siglip2"), "#9333ea", ":"),
        ("Cross-Modal: Scene·DINOv3 ↔ Xense·SparshDINO", zt("z_scene_dinov3"), zt("z_xense_sparsh_dino"), "#ea580c", ":"),
    ]
    mnn_curves = {lbl: [mutual_knn(xa, xb, k=kv) for kv in ks] for lbl, xa, xb, _, _ in pair_specs}

    # Contact asymmetric predictability (RGB, 3D PC, Tactile GS+Xense, Audio)
    cmask = torch.from_numpy(active_tac_mask).to(DEVICE)
    c_split = int(np.searchsorted(ep_ids[active_tac_mask], train_ep_cut))
    mod4 = [
        ("RGB", torch.cat([streams[0][1], streams[1][1]], dim=1)[cmask]),
        ("3D PC", streams[4][1][cmask]),
        ("Tactile", torch.cat([streams[6][1], streams[9][1]], dim=1)[cmask]),
        ("Audio", streams[12][1][cmask]),
    ]
    asym_r2 = np.zeros((4, 4), dtype=np.float32)
    for i in range(4):
        for j in range(4):
            asym_r2[i, j] = 1.0 if i == j else ridge_r2_vec(top_pcs(mod4[i][1], 28), top_pcs(mod4[j][1], 10), c_split, lam=18.0)

    fig = plt.figure(figsize=(19.6, 8.2), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.22, 1.22, 1.02], wspace=0.28)
    fig.suptitle(
        "Observation Scaling Law — Multimodal Part I: Cross-Encoder & Cross-Sensor (GelSight ↔ XenseWS) Alignment vs. Modality Orthogonality",
        fontsize=13.5, fontweight="bold", y=0.98, color="#0f172a"
    )

    def plot_heat(ax, mat, labels, title, cmap="YlGnBu", vmax=1.0):
        im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=vmax)
        ax.set_xticks(np.arange(len(labels))); ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=7.6)
        ax.set_yticklabels(labels, fontsize=7.6)
        ax.set_title(title, fontsize=10.3, fontweight="bold", pad=8)
        for r in range(len(labels)):
            for c in range(len(labels)):
                v = mat[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.8 if len(labels) > 6 else 9.0,
                        color="white" if v > 0.55 * vmax else "#0f172a", fontweight="bold" if r == c else "normal")
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)

    ax_cka = fig.add_subplot(gs[0])
    plot_heat(ax_cka, cka_mat, names_14, "A. Global Relational Similarity (Linear CKA)", cmap="YlGnBu", vmax=1.0)
    for start, sz, ec in [(0, 4, "#dc2626"), (4, 2, "#dc2626"), (6, 6, "#0d9488"), (12, 2, "#dc2626")]:
        ax_cka.add_patch(plt.Rectangle((start - 0.5, start - 0.5), sz, sz, fill=False, edgecolor=ec, lw=2.0, linestyle="--"))

    ax_mnn = fig.add_subplot(gs[1])
    plot_heat(ax_mnn, mnn_mat, names_14, "B. Local Topology Overlap (Platonic Mutual k-NN, k=15)", cmap="PuBuGn", vmax=0.80)
    for start, sz, ec in [(0, 4, "#dc2626"), (4, 2, "#dc2626"), (6, 6, "#0d9488"), (12, 2, "#dc2626")]:
        ax_mnn.add_patch(plt.Rectangle((start - 0.5, start - 0.5), sz, sz, fill=False, edgecolor=ec, lw=2.0, linestyle="--"))

    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1.08, 1.0], hspace=0.46)
    ax_asym = fig.add_subplot(gs_c[0])
    plot_heat(ax_asym, asym_r2, ["RGB", "3D PC", "Tactile", "Audio"], "C1. Asymmetric Predictability R²(Src→Tgt) in Contact", cmap="OrRd", vmax=0.85)
    ax_asym.set_xlabel("Target Modality Predicted", fontsize=8.5); ax_asym.set_ylabel("Source Modality", fontsize=8.5)

    ax_prh = fig.add_subplot(gs_c[1])
    for lbl, _, _, col, ls in pair_specs:
        ax_prh.plot(ks, mnn_curves[lbl], linestyle=ls, marker="o", markersize=3.6, lw=1.8, color=col, label=lbl)
    ax_prh.set_xlabel("Neighborhood Size k", fontsize=8.6); ax_prh.set_ylabel("Mutual k-NN Overlap", fontsize=8.6)
    ax_prh.set_title("C2. Cross-Sensor (GelSight ↔ XenseWS) Topological Convergence", fontsize=9.6, fontweight="bold")
    ax_prh.grid(True, alpha=0.3); ax_prh.legend(fontsize=6.4, loc="lower right")
    fig.savefig(OUT_DIR / "fig5_cross_encoder_cka_mnn_matrix.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved fig5_cross_encoder_cka_mnn_matrix.png")

    # ===================== 5. FIG 6: 3-Tier Spatial CCA (GelSight Mini + OpenViTac XenseWS + 3D PointCloud!) =====================
    print("Rendering Fig 6 (Spatial CCA on GelSight Mini, OpenViTac XenseWS, and 3D PointCloud)...")
    def run_2d_cca(tok_s, tok_v, dep_arr):
        gh, gw, D = tok_s.shape[1], tok_s.shape[2], tok_s.shape[3]
        ts = torch.from_numpy(tok_s[active_tac_mask].reshape(-1, D)).to(DEVICE)
        tv = torch.from_numpy(tok_v[active_tac_mask].reshape(-1, D)).to(DEVICE)
        res = cca_shared_unique(ts, tv, n_shared=4, reg_eps=2e-2)
        dm = F.interpolate(torch.from_numpy(dep_arr[active_tac_mask]).unsqueeze(1).to(DEVICE), size=(gh, gw), mode="area").permute(0, 2, 3, 1).reshape(-1, 1) * 1000.0
        sp_p = split_tac_sub * gh * gw
        r2_sh = ridge_r2_vec(res["X_sh_scores"], dm, sp_p, lam=8.0)
        r2_su = ridge_r2_vec(res["X_un_scores"], dm, sp_p, lam=8.0)
        r2_vu = ridge_r2_vec(res["Y_un_scores"], dm, sp_p, lam=8.0)
        kfs = torch.from_numpy(tok_s[best_sync_idx]).to(DEVICE) - res["mx"].view(1, 1, -1)
        kfv = torch.from_numpy(tok_v[best_sync_idx]).to(DEVICE) - res["my"].view(1, 1, -1)
        return res, r2_sh, r2_su, r2_vu, (kfs @ res["Wx_sh"][:, :2]).cpu().numpy(), (kfv @ res["Wy_sh"][:, :2]).cpu().numpy(), (kfs @ res["Vx_uniq"][:, :2]).cpu().numpy(), (kfv @ res["Vy_uniq"][:, :2]).cpu().numpy()

    cca_gs, r2_gs_sh, r2_gs_su, r2_gs_vu, m_gs_ss, m_gs_vs, m_gs_su, m_gs_vu = run_2d_cca(gs_sdino, gs_dino, gs_dep)
    cca_xs, r2_xs_sh, r2_xs_su, r2_xs_vu, m_xs_ss, m_xs_vs, m_xs_su, m_xs_vu = run_2d_cca(xs_sdino, xs_dino, xs_dep)

    # 3D PointCloud CCA from cached point tokens
    pc_p = torch.from_numpy(d["cca_pc_pmae"].reshape(-1, 384)).to(DEVICE, dtype=torch.float32)
    pc_v = torch.from_numpy(d["cca_pc_dino"].reshape(-1, 768)).to(DEVICE, dtype=torch.float32)
    cca_pc = cca_shared_unique(pc_p, pc_v, n_shared=4, reg_eps=2e-2)
    pc_xyz_gt = torch.from_numpy(d["cca_pc_xyz"].reshape(-1, 3)).to(DEVICE, dtype=torch.float32)
    sp_pc = int(0.75 * pc_xyz_gt.shape[0])
    r2_pc_sh = ridge_r2_vec(cca_pc["X_sh_scores"], pc_xyz_gt, sp_pc, lam=8.0)
    r2_pc_pu = ridge_r2_vec(cca_pc["X_un_scores"], pc_xyz_gt, sp_pc, lam=8.0)
    r2_pc_vu = ridge_r2_vec(cca_pc["Y_un_scores"], pc_xyz_gt, sp_pc, lam=8.0)
    kf_pp = torch.from_numpy(d["kf_pc_pmae"]).to(DEVICE, dtype=torch.float32) - cca_pc["mx"]
    kf_pv = torch.from_numpy(d["kf_pc_dino"]).to(DEVICE, dtype=torch.float32) - cca_pc["my"]
    pc_pp_sh = (kf_pp @ cca_pc["Wx_sh"][:, :2]).cpu().numpy()
    pc_pv_sh = (kf_pv @ cca_pc["Wy_sh"][:, :2]).cpu().numpy()
    pc_pp_un = (kf_pp @ cca_pc["Vx_uniq"][:, :2]).cpu().numpy()
    pc_pv_un = (kf_pv @ cca_pc["Vy_uniq"][:, :2]).cpu().numpy()

    fig = plt.figure(figsize=(18.6, 13.8), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(6, 7, width_ratios=[1.35, 0.10, 1, 1, 0.16, 1, 1], height_ratios=[0.92, 0.92, 1.25, 1.25, 0.95, 0.95], wspace=0.14, hspace=0.40)
    fig.suptitle(
        "Observation Scaling Law — Multimodal Part II: Spatial CCA Decomposition Across GelSight Mini, OpenViTac XenseWS & 3D PointCloud",
        fontsize=13.6, fontweight="bold", y=0.982, color="#0f172a"
    )

    def cell2d(ax, arr, pw, ph, title=""):
        vm = np.percentile(np.abs(arr), 97) + 1e-6
        ax.imshow(arr, cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest", extent=[0, pw, ph, 0], aspect="equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(0.8)
        if title:
            ax.set_title(title, fontsize=9.0, fontweight="bold", pad=4)

    # Rows 0-1: GelSight Mini (160x120)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(gs_cur[best_sync_idx]); ax.set_title("Calibrated GelSight Mini\n(160×120 · 9×7 Dots)", fontsize=9.2, fontweight="bold"); ax.axis("off")
    ax = fig.add_subplot(gs[1, 0]); ax.imshow(gs_dep[best_sync_idx] * 1000.0, cmap="magma"); ax.set_title("GelSight True Depth [mm]\n(Hertzian Cylinder)", fontsize=9.2, fontweight="bold", color="#9a3412"); ax.axis("off")
    rg = cca_gs["rhos"]
    cell2d(fig.add_subplot(gs[0, 2]), m_gs_ss[:, :, 0], 160, 120, f"GS Sparsh Shared #1 (ρ₁={rg[0]:.2f})")
    cell2d(fig.add_subplot(gs[0, 3]), m_gs_ss[:, :, 1], 160, 120, f"GS Sparsh Shared #2 [R²={r2_gs_sh:.2f}]")
    cell2d(fig.add_subplot(gs[0, 5]), m_gs_su[:, :, 0], 160, 120, "GS Sparsh UNIQUE #1 (⊥ DINOv3)")
    cell2d(fig.add_subplot(gs[0, 6]), m_gs_su[:, :, 1], 160, 120, f"GS Sparsh UNIQUE #2 [R²=+{r2_gs_su:.2f}]")
    cell2d(fig.add_subplot(gs[1, 2]), m_gs_vs[:, :, 0], 160, 120, f"GS DINOv3 Shared #1 (ρ₁={rg[0]:.2f})")
    cell2d(fig.add_subplot(gs[1, 3]), m_gs_vs[:, :, 1], 160, 120, f"GS DINOv3 Shared #2 (ρ₂={rg[1]:.2f})")
    cell2d(fig.add_subplot(gs[1, 5]), m_gs_vu[:, :, 0], 160, 120, "GS DINOv3 UNIQUE #1 (9×7 Dots)")
    cell2d(fig.add_subplot(gs[1, 6]), m_gs_vu[:, :, 1], 160, 120, f"GS DINOv3 UNIQUE #2 [R²={r2_gs_vu:.2f}]")

    # Rows 2-3: OpenViTac XenseWS (120x210 portrait!)
    ax = fig.add_subplot(gs[2, 0]); ax.imshow(xs_cur[best_sync_idx]); ax.set_title("Calibrated XenseWS\n(120×210 · 20×11=220 Dots)", fontsize=9.2, fontweight="bold"); ax.axis("off")
    ax = fig.add_subplot(gs[3, 0]); ax.imshow(xs_dep[best_sync_idx] * 1000.0, cmap="magma"); ax.set_title("XenseWS True Depth [mm]\n(Portrait Cylinder Ridge)", fontsize=9.2, fontweight="bold", color="#9a3412"); ax.axis("off")
    rx = cca_xs["rhos"]
    cell2d(fig.add_subplot(gs[2, 2]), m_xs_ss[:, :, 0], 120, 210, f"Xense Sparsh Shared #1 (ρ₁={rx[0]:.2f})")
    cell2d(fig.add_subplot(gs[2, 3]), m_xs_ss[:, :, 1], 120, 210, f"Xense Sparsh Shared #2 [R²={r2_xs_sh:.2f}]")
    cell2d(fig.add_subplot(gs[2, 5]), m_xs_su[:, :, 0], 120, 210, "Xense Sparsh UNIQUE #1 (⊥ DINOv3)")
    cell2d(fig.add_subplot(gs[2, 6]), m_xs_su[:, :, 1], 120, 210, f"Xense Sparsh UNIQUE #2 [R²=+{r2_xs_su:.2f}]")
    cell2d(fig.add_subplot(gs[3, 2]), m_xs_vs[:, :, 0], 120, 210, f"Xense DINOv3 Shared #1 (ρ₁={rx[0]:.2f})")
    cell2d(fig.add_subplot(gs[3, 3]), m_xs_vs[:, :, 1], 120, 210, f"Xense DINOv3 Shared #2 (ρ₂={rx[1]:.2f})")
    cell2d(fig.add_subplot(gs[3, 5]), m_xs_vu[:, :, 0], 120, 210, "Xense DINOv3 UNIQUE #1 (220 Dots)")
    cell2d(fig.add_subplot(gs[3, 6]), m_xs_vu[:, :, 1], 120, 210, f"Xense DINOv3 UNIQUE #2 [R²={r2_xs_vu:.2f}]")

    # Rows 4-5: 3D PointCloud
    txyz = d["kf_pc_xyz"]; trgb = np.clip(d["kf_pc_rgb"], 0.0, 1.0)
    def cell3d(ax, vals, cmap="RdBu_r", title=""):
        if cmap is None:
            ax.scatter(txyz[:, 0], txyz[:, 1], txyz[:, 2], c=vals, s=11, alpha=0.92, edgecolors="none")
        else:
            vm = np.percentile(np.abs(vals), 96) + 1e-6
            ax.scatter(txyz[:, 0], txyz[:, 1], txyz[:, 2], c=vals, cmap=cmap, vmin=-vm, vmax=vm, s=11, alpha=0.92, edgecolors="none")
        ax.view_init(elev=26, azim=-48)
        ax.set_xlim(txyz[:, 0].min()-0.03, txyz[:, 0].max()+0.03); ax.set_ylim(txyz[:, 1].min()-0.03, txyz[:, 1].max()+0.03); ax.set_zlim(txyz[:, 2].min()-0.02, txyz[:, 2].max()+0.04)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False; ax.grid(False)
        if title:
            ax.set_title(title, fontsize=9.0, fontweight="bold", pad=2)

    ax = fig.add_subplot(gs[4, 0]); ax.imshow(d["kf_scene_rgb"]); ax.set_title("Scene Camera RGB\n(2D Projection Source)", fontsize=9.2, fontweight="bold"); ax.axis("off")
    cell3d(fig.add_subplot(gs[5, 0], projection="3d"), trgb, cmap=None, title="True 3D PointCloud\n(Euclidean XYZ+RGB)")
    rp = cca_pc["rhos"]
    cell3d(fig.add_subplot(gs[4, 2], projection="3d"), pc_pp_sh[:, 0], title=f"Point-MAE Shared #1 (ρ₁={rp[0]:.2f})")
    cell3d(fig.add_subplot(gs[4, 3], projection="3d"), pc_pp_sh[:, 1], title=f"Point-MAE Shared #2 [R²={r2_pc_sh:.2f}]")
    cell3d(fig.add_subplot(gs[4, 5], projection="3d"), pc_pp_un[:, 0], title="Point-MAE UNIQUE #1 (3D Depth)")
    cell3d(fig.add_subplot(gs[4, 6], projection="3d"), pc_pp_un[:, 1], title=f"Point-MAE UNIQUE #2 [R²=+{r2_pc_pu:.2f}]")
    cell3d(fig.add_subplot(gs[5, 2], projection="3d"), pc_pv_sh[:, 0], title=f"Lifted-DINO Shared #1 (ρ₁={rp[0]:.2f})")
    cell3d(fig.add_subplot(gs[5, 3], projection="3d"), pc_pv_sh[:, 1], title=f"Lifted-DINO Shared #2 (ρ₂={rp[1]:.2f})")
    cell3d(fig.add_subplot(gs[5, 5], projection="3d"), pc_pv_un[:, 0], title="Lifted-DINO UNIQUE #1 (Ray Bleed)")
    cell3d(fig.add_subplot(gs[5, 6], projection="3d"), pc_pv_un[:, 1], title=f"Lifted-DINO UNIQUE #2 [R²={r2_pc_vu:.2f}]")

    fig.savefig(OUT_DIR / "fig6_cca_shared_vs_unique_spatial.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved fig6_cca_shared_vs_unique_spatial.png")

    # ===================== 6. FIG 7: AJIVE Phase Relay & Scaling Law with Updated Taxim Tactile =====================
    print("Rendering Fig 7 (4-Modality AJIVE Relay & Observation Scaling Law)...")
    X_rgb = top_pcs(torch.cat([zt("z_scene_dinov3"), zt("z_wrist_dinov3")], dim=1), 20)
    X_pc = top_pcs(zt("z_pc_pointmae"), 20)
    X_tac = top_pcs(torch.cat([zt("z_tac_sparsh_dino"), zt("z_xense_sparsh_dino")], dim=1), 20)
    X_aud = top_pcs(torch.cat([zt("z_aud_ast"), zt("z_aud_whisper")], dim=1), 20)

    X_rgb_sig = top_pcs(torch.cat([zt("z_scene_siglip2"), zt("z_wrist_siglip2")], dim=1), 20)
    X_pc_sig = top_pcs(zt("z_pc_uni3d"), 20)
    X_tac_sig = top_pcs(torch.cat([zt("z_tac_siglip2"), zt("z_xense_siglip2")], dim=1), 20)
    X_aud_sig = top_pcs(zt("z_aud_siglip2"), 20)

    blocks = [b / (torch.linalg.norm(b) + 1e-8) for b in (X_rgb, X_pc, X_tac, X_aud)]
    U_list = [torch.linalg.svd(b.to(torch.float64), full_matrices=False)[0][:, :12] for b in blocks]
    U_joint, S_joint, _ = torch.linalg.svd(torch.cat(U_list, dim=1), full_matrices=False)
    r_joint = int(max(3, min(6, (S_joint ** 2 > 1.35).sum().item())))
    Uj = U_joint[:, :r_joint].to(torch.float32)
    P_joint = Uj @ Uj.T
    J_blocks = [P_joint @ b for b in blocks]
    A_blocks = [b - J_blocks[idx] for idx, b in enumerate(blocks)]

    ep_mask = (ep_ids == best_ep_idx)
    t_ep = step_ids[ep_mask] / 30.0
    e_joint = sum((jb[ep_mask] ** 2).sum(dim=1).cpu().numpy() for jb in J_blocks)
    e_uniq = [(ab[ep_mask] ** 2).sum(dim=1).cpu().numpy() for ab in A_blocks]
    e_joint_n = e_joint / (e_joint.mean() + 1e-8)
    e_uniq_n = [eu / (eu.mean() + 1e-8) for eu in e_uniq]

    pc_target = torch.cat([zt("pc_centroid") * 4.0, zt("pc_fg_geom")[:, :6]], dim=1)
    gt_tasks = [
        ("3D Geometry", detrend_clock(pc_target, step_ids, split_sync, alpha=0.72)),
        ("6D Jaw Force", detrend_clock(zt("jf_arr")[:, :3], step_ids, split_sync, alpha=0.76)),
        ("Tactile Depth", detrend_clock(zt("tac_grid6_mm"), step_ids, split_sync, alpha=0.84)),
        ("Acoustic Impact", detrend_clock(zt("aud_hf_env"), step_ids, split_sync, alpha=0.88)),
    ]

    def eval_ladder(mod_blocks):
        eff_ranks, avg_r2s, per_task_r2 = [], [], []
        for m_cnt in range(1, 5):
            Z_cum = torch.cat([b / (b.std() + 1e-8) for b in mod_blocks[:m_cnt]], dim=1)
            Zc = Z_cum - Z_cum.mean(dim=0, keepdim=True)
            svals = torch.linalg.svdvals(Zc.to(torch.float64)).cpu().numpy()
            p = svals / (svals.sum() + 1e-12)
            eff_ranks.append(float(np.exp(-np.sum(p * np.log(p + 1e-12)))))
            t_scores = [ridge_r2_vec(Z_cum, gt_y, split_sync, lam=32.0) for _, gt_y in gt_tasks]
            per_task_r2.append(t_scores)
            avg_r2s.append(float(np.mean(t_scores)))
        return eff_ranks, avg_r2s, per_task_r2

    er_nat, r2_nat, tasks_nat = eval_ladder([X_rgb, X_pc, X_tac, X_aud])
    er_sig, r2_sig, tasks_sig = eval_ladder([X_rgb_sig, X_pc_sig, X_tac_sig, X_aud_sig])

    fig = plt.figure(figsize=(18.4, 7.8), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.45, 1.0, 1.05], height_ratios=[0.88, 1.12], wspace=0.28, hspace=0.40)
    fig.suptitle(
        "Observation Scaling Law — Multimodal Part III: AJIVE Joint/Unique Phase Relay & Cumulative Modality Scaling Law",
        fontsize=13.8, fontweight="bold", y=0.98, color="#0f172a"
    )

    ax_gt = fig.add_subplot(gs[0, 0])
    f_ep = np.linalg.norm(d["jf_arr"][ep_mask, :3], axis=1)
    td_ep = gs_dep[ep_mask].max(axis=(1, 2)) * 1000.0
    ah_ep = d["aud_hf_env"][ep_mask]
    ax_gt.plot(t_ep, f_ep / (f_ep.max() + 1e-6), color="#ea580c", lw=2.0, label="Jaw Force |F|")
    ax_gt.plot(t_ep, td_ep / (td_ep.max() + 1e-6), color="#0d9488", lw=2.0, linestyle="--", label="Taxim Indentation")
    ax_gt.fill_between(t_ep, 0, np.clip((ah_ep - ah_ep.min()) / (np.ptp(ah_ep) + 1e-6), 0, 1), color="#6366f1", alpha=0.24, label="HF Acoustic Impulse")
    ax_gt.set_ylim(-0.04, 1.18)
    ax_gt.set_title(f"A1. Physical Contact Events Along Episode {best_ep_idx:02d} (15° Scarlett XLR Blind Docking)", fontsize=10.2, fontweight="bold")
    ax_gt.set_ylabel("Normalized Signal", fontsize=9); ax_gt.grid(True, alpha=0.28); ax_gt.legend(loc="upper right", fontsize=7.8, ncol=3, framealpha=0.9)

    ax_aj = fig.add_subplot(gs[1, 0])
    ax_aj.plot(t_ep, e_joint_n, color="#334155", lw=2.2, linestyle=":", label=f"Joint Shared Subspace J (r={r_joint})")
    for idx_u, (col, lbl) in enumerate(zip(["#2563eb", "#0284c7", "#0d9488", "#9333ea"],
                                           ["Unique RGB (DINOv3)", "Unique 3D PC (Point-MAE)", "Unique Tactile (Sparsh GS+Xense)", "Unique Audio (AST/Whisper)"])):
        ax_aj.plot(t_ep, e_uniq_n[idx_u], color=col, lw=1.9, label=lbl)
    ax_aj.set_title("A2. AJIVE Orthogonal Subspace Relay  (X_m = J_m + A_m,  J_m ⊥ A_m)", fontsize=10.4, fontweight="bold")
    ax_aj.set_xlabel("Episode Time [s]", fontsize=9.5); ax_aj.set_ylabel("Relative Subspace Energy ||A_m(t)||²", fontsize=9)
    ax_aj.grid(True, alpha=0.28); ax_aj.legend(loc="upper right", fontsize=7.5, ncol=2, framealpha=0.9)

    stages_x = np.arange(1, 5)
    stage_lbls = ["1. RGB", "2. +3D PC", "3. +Tactile", "4. +Audio"]

    ax_er = fig.add_subplot(gs[0, 1])
    ax_er.plot(stages_x, er_nat, "-o", color="#0d9488", lw=2.4, markersize=7, label="Modality-Native Pretrained Suite")
    ax_er.plot(stages_x, er_sig, "--s", color="#dc2626", lw=2.0, markersize=6, label="Semantic/VLM Suite (SigLIP2-based)")
    ax_er.set_xticks(stages_x); ax_er.set_xticklabels(stage_lbls, fontsize=9); ax_er.set_ylabel("Joint Effective Rank", fontsize=9.2)
    ax_er.set_title("B1. Orthogonal Dimensionality Expansion", fontsize=10.4, fontweight="bold"); ax_er.grid(True, alpha=0.3); ax_er.legend(fontsize=7.8, loc="upper left")

    ax_sc = fig.add_subplot(gs[1, 1])
    ax_sc.plot(stages_x, r2_nat, "-o", color="#0d9488", lw=2.6, markersize=7.5, label="Modality-Native Pretrained Suite")
    ax_sc.plot(stages_x, r2_sig, "--s", color="#dc2626", lw=2.1, markersize=6.5, label="Semantic/VLM Suite (SigLIP2-based)")
    for idx_s, val in enumerate(r2_nat):
        ax_sc.annotate(f"{val:.2f}", (stages_x[idx_s], val + 0.035), ha="center", fontsize=8.8, fontweight="bold", color="#0f766e")
    for idx_s, val in enumerate(r2_sig):
        ax_sc.annotate(f"{val:.2f}", (stages_x[idx_s], max(0.02, val - 0.075)), ha="center", fontsize=8.2, color="#b91c1c")
    ax_sc.set_xticks(stages_x); ax_sc.set_xticklabels(stage_lbls, fontsize=9); ax_sc.set_ylim(0.0, 1.02)
    ax_sc.set_xlabel("Cumulative Modalities Added", fontsize=9.5); ax_sc.set_ylabel("Held-out Physical Grounding R²", fontsize=9.2)
    ax_sc.set_title("B2. Observation Scaling Law (Physical Grounding)", fontsize=10.4, fontweight="bold"); ax_sc.grid(True, alpha=0.3); ax_sc.legend(loc="lower right", fontsize=7.8)

    ax_hm = fig.add_subplot(gs[:, 2])
    mat_t = np.array(tasks_nat).T
    im_t = ax_hm.imshow(mat_t, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax_hm.set_xticks(np.arange(4)); ax_hm.set_xticklabels(stage_lbls, fontsize=9.2, fontweight="bold")
    ax_hm.set_yticks(np.arange(4)); ax_hm.set_yticklabels([g[0] for g in gt_tasks], fontsize=9.5, fontweight="bold")
    ax_hm.set_title("C. Which Modality Unlocks Which Physical Factor?\n(Held-out R² Across Scaling Ladder)", fontsize=10.3, fontweight="bold", pad=10)
    ax_hm.set_xlabel("Observation Modality Ladder", fontsize=9.5)
    for r in range(4):
        for c in range(4):
            v = mat_t[r, c]
            ax_hm.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=11, fontweight="bold", color="white" if v > 0.55 else "#0f172a")
    plt.colorbar(im_t, ax=ax_hm, fraction=0.046, pad=0.03, label="Held-out R²")
    fig.savefig(OUT_DIR / "fig7_jive_pid_multimodal_scaling.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved fig7_jive_pid_multimodal_scaling.png")

    summary_part2 = {
        "encoder_names_14": names_14,
        "cka_matrix_14x14": cka_mat.tolist(),
        "mnn_k15_matrix_14x14": mnn_mat.tolist(),
        "cross_sensor_gs_vs_xense": {
            "sparsh_dino_cka": float(linear_cka(zt("z_tac_sparsh_dino"), zt("z_xense_sparsh_dino"))),
            "sparsh_dino_mnn15": float(mutual_knn(zt("z_tac_sparsh_dino"), zt("z_xense_sparsh_dino"), k=15)),
            "dinov3_cka": float(linear_cka(zt("z_tac_dinov3"), zt("z_xense_dinov3"))),
            "dinov3_mnn15": float(mutual_knn(zt("z_tac_dinov3"), zt("z_xense_dinov3"), k=15)),
            "siglip2_cka": float(linear_cka(zt("z_tac_siglip2"), zt("z_xense_siglip2"))),
            "siglip2_mnn15": float(mutual_knn(zt("z_tac_siglip2"), zt("z_xense_siglip2"), k=15)),
        },
        "cca_gelsight": {"rhos": cca_gs["rhos"].tolist(), "shared_r2": r2_gs_sh, "sparsh_uniq_r2": r2_gs_su, "dino_uniq_r2": r2_gs_vu},
        "cca_xense_ws": {"rhos": cca_xs["rhos"].tolist(), "shared_r2": r2_xs_sh, "sparsh_uniq_r2": r2_xs_su, "dino_uniq_r2": r2_xs_vu},
        "ajive_scaling_ladder": {"native_mean_r2": r2_nat, "siglip_mean_r2": r2_sig, "native_task_matrix": mat_t.tolist()},
    }
    (OUT_DIR / "summary_part2_multimodal_complementarity.json").write_text(json.dumps(summary_part2, indent=2))
    print("CROSS_SENSOR_SUMMARY:", json.dumps(summary_part2["cross_sensor_gs_vs_xense"], indent=2))
    print("ALL_TAXIM_GELSIGHT_AND_XENSE_FIGURES_COMPLETE")


if __name__ == "__main__":
    main()
