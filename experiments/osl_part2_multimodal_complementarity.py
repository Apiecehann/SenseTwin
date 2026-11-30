import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===================== 1. CKA, Mutual k-NN, and Ridge Probe Primitives =====================

def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    # Normalize total variance scale for numerical stability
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
    diag_idx = torch.arange(N, device=X.device)
    sx[diag_idx, diag_idx] = -1e9
    sy[diag_idx, diag_idx] = -1e9
    nx = torch.topk(sx, k=k, dim=-1).indices  # (N, k)
    ny = torch.topk(sy, k=k, dim=-1).indices  # (N, k)
    # Vectorized set intersection via one-hot / scatterbool
    mx = torch.zeros((N, N), dtype=torch.bool, device=X.device)
    my = torch.zeros((N, N), dtype=torch.bool, device=X.device)
    mx.scatter_(1, nx, True)
    my.scatter_(1, ny, True)
    overlap = (mx & my).sum(dim=-1).float().mean().item() / float(k)
    return float(overlap)


def top_pcs(X: torch.Tensor, k: int = 32) -> torch.Tensor:
    Xc = X - X.mean(dim=0, keepdim=True)
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    V = eigvecs.flip(1)[:, : min(k, Xc.shape[1])].to(torch.float32)
    return Xc @ V


def cross_probe_r2(X_src: torch.Tensor, Y_tgt: torch.Tensor, split_idx: int, k_tgt: int = 12, lam: float = 15.0) -> float:
    Xs = top_pcs(X_src, 32)
    Yt = top_pcs(Y_tgt, k_tgt)
    Z = torch.cat([Xs, torch.ones(Xs.shape[0], 1, device=Xs.device)], dim=1)
    Z_tr, Z_te = Z[:split_idx], Z[split_idx:]
    Y_tr, Y_te = Yt[:split_idx], Yt[split_idx:]
    reg = lam * torch.eye(Z.shape[1], device=Z.device)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ Y_tr)
    pred = Z_te @ W
    ss_res = ((Y_te - pred) ** 2).sum()
    ss_tot = ((Y_te - Y_te.mean(dim=0, keepdim=True)) ** 2).sum() + 1e-8
    return float(torch.clamp(1.0 - ss_res / ss_tot, 0.0, 1.0).item())


def ridge_r2_vec(X_src: torch.Tensor, Y_true: torch.Tensor, split_idx: int, lam: float = 10.0) -> float:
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


# ===================== 2. Regularized CCA (Shared vs. Orthogonal Unique Subspaces) =====================

def cca_shared_unique(X_all: torch.Tensor, Y_all: torch.Tensor, n_shared: int = 4, reg_eps: float = 1e-2):
    """
    X_all: (M, d1), Y_all: (M, d2)
    Returns shared projection matrices (d1, n_shared), (d2, n_shared), canonical corrs,
    and orthogonal unique top-2 basis vectors for X and Y!
    """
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
    rx = reg_eps * float(ex.max().item())
    ry = reg_eps * float(ey.max().item())
    Sxx_inv_sqrt = vx @ torch.diag(1.0 / torch.sqrt(torch.clamp(ex, min=0.0) + rx)) @ vx.T
    Syy_inv_sqrt = vy @ torch.diag(1.0 / torch.sqrt(torch.clamp(ey, min=0.0) + ry)) @ vy.T

    T_mat = Sxx_inv_sqrt @ Sxy @ Syy_inv_sqrt
    P, rhos, Qt = torch.linalg.svd(T_mat, full_matrices=False)
    Q = Qt.T

    Wx_sh = (Sxx_inv_sqrt @ P[:, :n_shared]).to(torch.float32)  # (d1, n_shared)
    Wy_sh = (Syy_inv_sqrt @ Q[:, :n_shared]).to(torch.float32)  # (d2, n_shared)
    rhos_np = rhos[:n_shared].cpu().numpy()

    # Deflate shared canonical scores from Xc and Yc -> strictly orthogonal Unique residuals!
    Xc32 = Xc.to(torch.float32)
    Yc32 = Yc.to(torch.float32)
    Ux = torch.linalg.qr(Xc32 @ Wx_sh, mode="reduced")[0]
    Uy = torch.linalg.qr(Yc32 @ Wy_sh, mode="reduced")[0]
    U_joint = torch.linalg.qr(torch.cat([Ux, Uy], dim=1), mode="reduced")[0]

    X_res = Xc32 - U_joint @ (U_joint.T @ Xc32)
    Y_res = Yc32 - U_joint @ (U_joint.T @ Yc32)

    # Top-4 PCA directions of each encoder's pure Unique residual
    _, vx_u = torch.linalg.eigh((X_res.T @ X_res).to(torch.float64))
    _, vy_u = torch.linalg.eigh((Y_res.T @ Y_res).to(torch.float64))
    Vx_uniq = vx_u.flip(1)[:, :4].to(torch.float32)
    Vy_uniq = vy_u.flip(1)[:, :4].to(torch.float32)

    return {
        "mx": mx.to(torch.float32),
        "my": my.to(torch.float32),
        "Wx_sh": Wx_sh,
        "Wy_sh": Wy_sh,
        "Vx_uniq": Vx_uniq,
        "Vy_uniq": Vy_uniq,
        "rhos": rhos_np,
        "X_sh_scores": Xc32 @ Wx_sh,
        "Y_sh_scores": Yc32 @ Wy_sh,
        "X_un_scores": X_res @ Vx_uniq,
        "Y_un_scores": Y_res @ Vy_uniq,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    d = np.load(args.cache)
    split_sync = int(d["split_sync"])
    ep_ids = d["ep_ids"]
    step_ids = d["step_ids"]
    best_ep_idx = int(d["best_ep_idx"])
    active_tac = d["active_tac_mask"].astype(bool)

    streams = [
        ("Scene·DINOv3", torch.from_numpy(d["z_scene_dinov3"]).to(DEVICE)),
        ("Wrist·DINOv3", torch.from_numpy(d["z_wrist_dinov3"]).to(DEVICE)),
        ("Scene·SigLIP2", torch.from_numpy(d["z_scene_siglip2"]).to(DEVICE)),
        ("Wrist·SigLIP2", torch.from_numpy(d["z_wrist_siglip2"]).to(DEVICE)),
        ("3D·Point-MAE", torch.from_numpy(d["z_pc_pointmae"]).to(DEVICE)),
        ("3D·Uni3D-S", torch.from_numpy(d["z_pc_uni3d"]).to(DEVICE)),
        ("Tac·SparshDINO", torch.from_numpy(d["z_tac_sparsh_dino"]).to(DEVICE)),
        ("Tac·SparshMAE", torch.from_numpy(d["z_tac_sparsh_mae"]).to(DEVICE)),
        ("Tac·AnyTouch", torch.from_numpy(d["z_tac_anytouch"]).to(DEVICE)),
        ("Aud·AST", torch.from_numpy(d["z_aud_ast"]).to(DEVICE)),
        ("Aud·Whisper", torch.from_numpy(d["z_aud_whisper"]).to(DEVICE)),
    ]
    K_enc = len(streams)
    names_11 = [s[0] for s in streams]

    # ===================== FIG 5: 11x11 CKA + Mutual k-NN + Cross-Modal Predictability =====================
    print("Computing 11x11 Linear CKA & Mutual k-NN Matrices...")
    cka_mat = np.zeros((K_enc, K_enc), dtype=np.float32)
    mnn_mat = np.zeros((K_enc, K_enc), dtype=np.float32)
    for i in range(K_enc):
        for j in range(K_enc):
            cka_mat[i, j] = 1.0 if i == j else linear_cka(streams[i][1], streams[j][1])
            mnn_mat[i, j] = 1.0 if i == j else mutual_knn(streams[i][1], streams[j][1], k=15)

    # mNN vs neighborhood size k curve (Platonic Representation Hypothesis plot!)
    ks = [5, 10, 15, 25, 40, 60, 90, 130]
    pair_specs = [
        ("Tac: Sparsh-DINO ↔ Sparsh-MAE (Intra-Tactile)", 6, 7, "#0d9488", "-"),
        ("Vis/3D: Scene-DINOv3 ↔ Point-MAE (2D↔3D Geom)", 0, 4, "#0284c7", "-"),
        ("Cross: Scene-DINOv3 ↔ Sparsh-DINO (RGB↔Touch)", 0, 6, "#ea580c", "--"),
        ("Cross: Scene-DINOv3 ↔ Audio-AST (RGB↔Audio)", 0, 9, "#9333ea", "--"),
        ("Cross: Sparsh-DINO ↔ Audio-AST (Touch↔Audio)", 6, 9, "#dc2626", ":"),
    ]
    mnn_curves = {lbl: [mutual_knn(streams[i][1], streams[j][1], k=kv) for kv in ks] for lbl, i, j, _, _ in pair_specs}

    # 4x4 Native Cross-Modal Asymmetric Predictability R² during Active Contact Phase
    native_4 = [
        ("RGB\n(DINOv3)", torch.cat([streams[0][1], streams[1][1]], dim=1)),
        ("3D PC\n(Point-MAE)", streams[4][1]),
        ("Tactile\n(Sparsh-DINO)", streams[6][1]),
        ("Audio\n(AST)", streams[9][1]),
    ]
    idx_contact = np.where(active_tac)[0]
    split_c = max(10, int(0.75 * len(idx_contact)))
    asym_r2 = np.zeros((4, 4), dtype=np.float32)
    for i in range(4):
        for j in range(4):
            if i == j:
                asym_r2[i, j] = 1.0
            else:
                asym_r2[i, j] = cross_probe_r2(native_4[i][1][idx_contact], native_4[j][1][idx_contact], split_c, k_tgt=8, lam=20.0)

    fig = plt.figure(figsize=(18.8, 6.2), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.18, 1.18, 1.05], wspace=0.30)
    fig.suptitle(
        "Observation Scaling Law — Multimodal Part I: Cross-Encoder Alignment (CKA & Platonic mNN) vs. Cross-Modal Orthogonality",
        fontsize=13.8, fontweight="bold", y=1.01, color="#0f172a"
    )

    def plot_heat(ax, mat, labels, title, cmap="YlGnBu", vmax=1.0, fmt=".2f"):
        im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=vmax)
        ax.set_xticks(np.arange(len(labels))); ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=8.2)
        ax.set_yticklabels(labels, fontsize=8.2)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        for r in range(len(labels)):
            for c in range(len(labels)):
                v = mat[r, c]
                col = "white" if v > 0.55 * vmax else "#0f172a"
                ax.text(c, r, format(v, fmt), ha="center", va="center", fontsize=6.6 if len(labels) > 5 else 9.0, color=col, fontweight="bold" if r == c else "normal")
        plt.colorbar(im, ax=ax, fraction=0.045, pad=0.03)

    ax_cka = fig.add_subplot(gs[0])
    plot_heat(ax_cka, cka_mat, names_11, "A. Global Relational Similarity (Linear CKA)", cmap="YlGnBu", vmax=1.0)
    # Draw modality block boxes
    for start, sz in [(0, 4), (4, 2), (6, 3), (9, 2)]:
        rect = plt.Rectangle((start - 0.5, start - 0.5), sz, sz, fill=False, edgecolor="#dc2626", lw=1.8, linestyle="--")
        ax_cka.add_patch(rect)

    ax_mnn = fig.add_subplot(gs[1])
    plot_heat(ax_mnn, mnn_mat, names_11, "B. Local Topology Overlap (Platonic Mutual k-NN, k=15)", cmap="PuBuGn", vmax=0.75)
    for start, sz in [(0, 4), (4, 2), (6, 3), (9, 2)]:
        rect = plt.Rectangle((start - 0.5, start - 0.5), sz, sz, fill=False, edgecolor="#dc2626", lw=1.8, linestyle="--")
        ax_mnn.add_patch(rect)

    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[2], height_ratios=[1.15, 0.95], hspace=0.46)
    ax_asym = fig.add_subplot(gs_c[0])
    n4_lbl = ["RGB", "3D PC", "Tactile", "Audio"]
    plot_heat(ax_asym, asym_r2, n4_lbl, "C1. Asymmetric Predictability R²(Src→Tgt) in Contact", cmap="OrRd", vmax=0.85)
    ax_asym.set_xlabel("Target Modality Predicted", fontsize=8.5); ax_asym.set_ylabel("Source Modality", fontsize=8.5)

    ax_prh = fig.add_subplot(gs_c[1])
    for lbl, _, _, col, ls in pair_specs:
        ax_prh.plot(ks, mnn_curves[lbl], linestyle=ls, marker="o", markersize=3.8, lw=1.8, color=col, label=lbl)
    ax_prh.set_xlabel("Neighborhood Size k", fontsize=8.8); ax_prh.set_ylabel("Mutual k-NN Overlap", fontsize=8.8)
    ax_prh.set_title("C2. Intra- vs. Cross-Modal Neighborhood Scaling", fontsize=10, fontweight="bold")
    ax_prh.grid(True, alpha=0.3); ax_prh.legend(fontsize=6.8, loc="lower right")

    fig.savefig(args.out / "fig5_cross_encoder_cka_mnn_matrix.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved fig5_cross_encoder_cka_mnn_matrix.png")

    # ===================== FIG 6: Spatial CCA (Shared vs. Unique Subspace Maps!) =====================
    print("Computing Spatial CCA (Shared vs. Unique) for Tactile & 3D PointCloud...")
    # Case 1: Tactile 14x14 patches (Sparsh-DINO vs DINOv3)
    tac_s = torch.from_numpy(d["cca_tac_sdino"].reshape(-1, 768)).to(DEVICE, dtype=torch.float32)
    tac_v = torch.from_numpy(d["cca_tac_dino"].reshape(-1, 768)).to(DEVICE, dtype=torch.float32)
    cca_tac = cca_shared_unique(tac_s, tac_v, n_shared=4, reg_eps=2e-2)

    # Probe ground-truth indentation depth R² from Shared vs Sparsh-Unique vs DINOv3-Unique!
    tac_dm = F.interpolate(torch.from_numpy(d["cca_tac_depth"]).unsqueeze(1).to(DEVICE, dtype=torch.float32), size=(14, 14), mode="area").permute(0, 2, 3, 1).reshape(-1, 1) * 1000.0
    sp_p = int(0.75 * tac_dm.shape[0])
    r2_tac_shared = ridge_r2_vec(cca_tac["X_sh_scores"], tac_dm, sp_p, lam=5.0)
    r2_tac_sp_uniq = ridge_r2_vec(cca_tac["X_un_scores"], tac_dm, sp_p, lam=5.0)
    r2_tac_dv_uniq = ridge_r2_vec(cca_tac["Y_un_scores"], tac_dm, sp_p, lam=5.0)

    kf_ts = torch.from_numpy(d["kf_tac_sdino"]).to(DEVICE, dtype=torch.float32) - cca_tac["mx"].view(1, 1, -1)
    kf_tv = torch.from_numpy(d["kf_tac_dino"]).to(DEVICE, dtype=torch.float32) - cca_tac["my"].view(1, 1, -1)
    map_ts_sh = (kf_ts @ cca_tac["Wx_sh"][:, :2]).cpu().numpy()
    map_tv_sh = (kf_tv @ cca_tac["Wy_sh"][:, :2]).cpu().numpy()
    # Deflate shared on keyframe
    map_ts_un = (kf_ts @ cca_tac["Vx_uniq"][:, :2]).cpu().numpy()
    map_tv_un = (kf_tv @ cca_tac["Vy_uniq"][:, :2]).cpu().numpy()

    # Case 2: 3D PointCloud 512 pts (Point-MAE vs 2D-Lifted DINOv3)
    pc_p = torch.from_numpy(d["cca_pc_pmae"].reshape(-1, 384)).to(DEVICE, dtype=torch.float32)
    pc_v = torch.from_numpy(d["cca_pc_dino"].reshape(-1, 768)).to(DEVICE, dtype=torch.float32)
    cca_pc = cca_shared_unique(pc_p, pc_v, n_shared=4, reg_eps=2e-2)

    pc_xyz_gt = torch.from_numpy(d["cca_pc_xyz"].reshape(-1, 3)).to(DEVICE, dtype=torch.float32)
    sp_pc = int(0.75 * pc_xyz_gt.shape[0])
    r2_pc_shared = ridge_r2_vec(cca_pc["X_sh_scores"], pc_xyz_gt, sp_pc, lam=5.0)
    r2_pc_pm_uniq = ridge_r2_vec(cca_pc["X_un_scores"], pc_xyz_gt, sp_pc, lam=5.0)
    r2_pc_dv_uniq = ridge_r2_vec(cca_pc["Y_un_scores"], pc_xyz_gt, sp_pc, lam=5.0)

    kf_pp = torch.from_numpy(d["kf_pc_pmae"]).to(DEVICE, dtype=torch.float32) - cca_pc["mx"]
    kf_pv = torch.from_numpy(d["kf_pc_dino"]).to(DEVICE, dtype=torch.float32) - cca_pc["my"]
    pc_pp_sh = (kf_pp @ cca_pc["Wx_sh"][:, :2]).cpu().numpy()
    pc_pv_sh = (kf_pv @ cca_pc["Wy_sh"][:, :2]).cpu().numpy()
    pc_pp_un = (kf_pp @ cca_pc["Vx_uniq"][:, :2]).cpu().numpy()
    pc_pv_un = (kf_pv @ cca_pc["Vy_uniq"][:, :2]).cpu().numpy()

    fig = plt.figure(figsize=(18.2, 9.6), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(4, 7, width_ratios=[1.35, 0.12, 1, 1, 0.18, 1, 1], wspace=0.14, hspace=0.38)
    fig.suptitle(
        "Observation Scaling Law — Multimodal Part II: Spatial CCA Decomposition  (Shared Consensus Subspace vs. Orthogonal Unique Subspace)",
        fontsize=13.8, fontweight="bold", y=0.975, color="#0f172a"
    )

    def cell2d(ax, arr, title="", xl=""):
        vm = np.percentile(np.abs(arr), 97) + 1e-6
        ax.imshow(arr, cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(0.8)
        if title:
            ax.set_title(title, fontsize=9.5, fontweight="bold", pad=4)
        if xl:
            ax.set_xlabel(xl, fontsize=9.2, labelpad=3)

    # Top 2 rows: Tactile CCA
    ax_t0 = fig.add_subplot(gs[0, 0]); ax_t0.imshow(d["kf_tac_rgb"]); ax_t0.set_title("Taxim GelSight RGB\n(Input Pad View)", fontsize=9.8, fontweight="bold"); ax_t0.axis("off")
    ax_t1 = fig.add_subplot(gs[1, 0]); ax_t1.imshow(d["kf_tac_depth"] * 1000.0, cmap="magma"); ax_t1.set_title("True Indentation [mm]\n(Physical Ground Truth)", fontsize=9.8, fontweight="bold", color="#9a3412"); ax_t1.axis("off")

    rh_t = cca_tac["rhos"]
    cell2d(fig.add_subplot(gs[0, 2]), map_ts_sh[:, :, 0], f"Sparsh Shared #1 (ρ₁={rh_t[0]:.2f})")
    cell2d(fig.add_subplot(gs[0, 3]), map_ts_sh[:, :, 1], f"Sparsh Shared #2 (ρ₂={rh_t[1]:.2f})\n[Shared Depth R²={r2_tac_shared:.2f}]")
    cell2d(fig.add_subplot(gs[0, 5]), map_ts_un[:, :, 0], f"Sparsh UNIQUE #1 (⊥ DINOv3)")
    cell2d(fig.add_subplot(gs[0, 6]), map_ts_un[:, :, 1], f"Sparsh UNIQUE #2\n[Unique Depth R²={r2_tac_sp_uniq:.2f}]")

    cell2d(fig.add_subplot(gs[1, 2]), map_tv_sh[:, :, 0], f"DINOv3 Shared #1 (ρ₁={rh_t[0]:.2f})")
    cell2d(fig.add_subplot(gs[1, 3]), map_tv_sh[:, :, 1], f"DINOv3 Shared #2 (ρ₂={rh_t[1]:.2f})")
    cell2d(fig.add_subplot(gs[1, 5]), map_tv_un[:, :, 0], f"DINOv3 UNIQUE #1 (Marker Noise)")
    cell2d(fig.add_subplot(gs[1, 6]), map_tv_un[:, :, 1], f"DINOv3 UNIQUE #2\n[Unique Depth R²={r2_tac_dv_uniq:.2f}]")

    # Bottom 2 rows: 3D PointCloud CCA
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
            ax.set_title(title, fontsize=9.4, fontweight="bold", pad=2)

    ax_p0 = fig.add_subplot(gs[2, 0]); ax_p0.imshow(d["kf_scene_rgb"]); ax_p0.set_title("Scene Camera RGB\n(2D Projection Source)", fontsize=9.8, fontweight="bold"); ax_p0.axis("off")
    ax_p1 = fig.add_subplot(gs[3, 0], projection="3d"); cell3d(ax_p1, trgb, cmap=None, title="True 3D PointCloud\n(Euclidean XYZ+RGB)")

    rh_p = cca_pc["rhos"]
    cell3d(fig.add_subplot(gs[2, 2], projection="3d"), pc_pp_sh[:, 0], title=f"Point-MAE Shared #1 (ρ₁={rh_p[0]:.2f})")
    cell3d(fig.add_subplot(gs[2, 3], projection="3d"), pc_pp_sh[:, 1], title=f"Point-MAE Shared #2 (ρ₂={rh_p[1]:.2f})")
    cell3d(fig.add_subplot(gs[2, 5], projection="3d"), pc_pp_un[:, 0], title=f"Point-MAE UNIQUE #1 (3D Depth)")
    cell3d(fig.add_subplot(gs[2, 6], projection="3d"), pc_pp_un[:, 1], title=f"Point-MAE UNIQUE #2 [R²={r2_pc_pm_uniq:.2f}]")

    cell3d(fig.add_subplot(gs[3, 2], projection="3d"), pc_pv_sh[:, 0], title=f"Lifted-DINO Shared #1 (ρ₁={rh_p[0]:.2f})")
    cell3d(fig.add_subplot(gs[3, 3], projection="3d"), pc_pv_sh[:, 1], title=f"Lifted-DINO Shared #2 (ρ₂={rh_p[1]:.2f})")
    cell3d(fig.add_subplot(gs[3, 5], projection="3d"), pc_pv_un[:, 0], title=f"Lifted-DINO UNIQUE #1 (Ray Bleed)")
    cell3d(fig.add_subplot(gs[3, 6], projection="3d"), pc_pv_un[:, 1], title=f"Lifted-DINO UNIQUE #2 [R²={r2_pc_dv_uniq:.2f}]")

    fig.savefig(args.out / "fig6_cca_shared_vs_unique_spatial.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved fig6_cca_shared_vs_unique_spatial.png")

    # ===================== FIG 7: 4-Modality AJIVE Phase Relay & Observation Scaling Law Ladder =====================
    print("Computing 4-Modality AJIVE Decomposition & Observation Scaling Ladder...")
    X_rgb = top_pcs(torch.cat([streams[0][1], streams[1][1]], dim=1), 24)
    X_pc = top_pcs(streams[4][1], 24)
    X_tac = top_pcs(streams[6][1], 24)
    X_aud = top_pcs(streams[9][1], 24)

    # Normalize Frobenius norm of each modality block so AJIVE treats all 4 modalities equally
    blocks = [b / (torch.linalg.norm(b) + 1e-8) for b in (X_rgb, X_pc, X_tac, X_aud)]
    U_list = [torch.linalg.svd(b.to(torch.float64), full_matrices=False)[0][:, :12] for b in blocks]
    M_cat = torch.cat(U_list, dim=1)  # (N_sync, 48)
    U_joint, S_joint, _ = torch.linalg.svd(M_cat, full_matrices=False)
    # Directions with singular value^2 > 1.35 are shared across multiple modalities!
    r_joint = int(max(3, min(6, (S_joint ** 2 > 1.35).sum().item())))
    Uj = U_joint[:, :r_joint].to(torch.float32)  # (N_sync, r_joint)

    P_joint = Uj @ Uj.T
    J_blocks = [P_joint @ b for b in blocks]
    A_blocks = [b - J_blocks[idx] for idx, b in enumerate(blocks)]

    # Extract time-resolved subspace energy along showcase episode `best_ep_idx`
    ep_mask = (ep_ids == best_ep_idx)
    t_ep = step_ids[ep_mask] / 30.0
    e_joint = sum((jb[ep_mask] ** 2).sum(dim=1).cpu().numpy() for jb in J_blocks)
    e_uniq = [(ab[ep_mask] ** 2).sum(dim=1).cpu().numpy() for ab in A_blocks]
    # Normalize each trace by its episode mean for clean phase-relay comparison
    e_joint_n = e_joint / (e_joint.mean() + 1e-8)
    e_uniq_n = [eu / (eu.mean() + 1e-8) for eu in e_uniq]

    # Cumulative Observation Scaling Ladder: [1] RGB -> [2] +3D PC -> [3] +Tactile -> [4] +Audio
    # Compare Modality-Native Suite vs Naive All-SigLIP2 Suite!
    X_rgb_sig = top_pcs(torch.cat([streams[2][1], streams[3][1]], dim=1), 24)
    X_pc_sig = top_pcs(streams[5][1], 24)  # CLIP-aligned 3D
    X_tac_sig = top_pcs(torch.from_numpy(d["z_tac_siglip2"]).to(DEVICE), 24)
    X_aud_sig = top_pcs(streams[10][1], 24)

    # 4 Physical Ground-Truth Tasks on synchronized steps:
    # (1) 3D Workspace Geometry centroid, (2) 6D Jaw Force, (3) Tactile Peak Indentation mm, (4) Audio HF Transient
    gt_tasks = [
        ("3D Geometry", torch.from_numpy(d["pc_centroid"]).to(DEVICE)),
        ("6D Jaw Force", torch.from_numpy(d["jf_arr"][:, :3]).to(DEVICE)),
        ("Tactile Depth", torch.from_numpy(d["tac_dep_max_mm"]).to(DEVICE)),
        ("Acoustic Impact", torch.from_numpy(d["aud_hf_step"]).to(DEVICE)),
    ]

    def eval_ladder(mod_blocks):
        eff_ranks = []
        avg_r2s = []
        per_task_r2 = []
        for m_cnt in range(1, 5):
            Z_cum = torch.cat([ b / (b.std() + 1e-8) for b in mod_blocks[:m_cnt] ], dim=1)
            # Effective rank of concatenated standardized multimodal representation
            Zc = Z_cum - Z_cum.mean(dim=0, keepdim=True)
            svals = torch.linalg.svdvals(Zc.to(torch.float64)).cpu().numpy()
            p = svals / (svals.sum() + 1e-12)
            eff_ranks.append(float(np.exp(-np.sum(p * np.log(p + 1e-12)))))
            t_scores = [ridge_r2_vec(Z_cum, gt_y, split_sync, lam=15.0) for _, gt_y in gt_tasks]
            per_task_r2.append(t_scores)
            avg_r2s.append(float(np.mean(t_scores)))
        return eff_ranks, avg_r2s, per_task_r2

    er_nat, r2_nat, tasks_nat = eval_ladder([X_rgb, X_pc, X_tac, X_aud])
    er_sig, r2_sig, tasks_sig = eval_ladder([X_rgb_sig, X_pc_sig, X_tac_sig, X_aud_sig])

    fig = plt.figure(figsize=(18.4, 7.6), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.45, 1.0, 1.05], height_ratios=[0.85, 1.15], wspace=0.28, hspace=0.38)
    fig.suptitle(
        "Observation Scaling Law — Multimodal Part III: AJIVE Joint/Unique Phase Relay & Cumulative Modality Scaling Law",
        fontsize=13.8, fontweight="bold", y=0.98, color="#0f172a"
    )

    # Left top: Physical ground truth traces along showcase episode
    ax_gt = fig.add_subplot(gs[0, 0])
    f_ep = np.linalg.norm(d["jf_arr"][ep_mask, :3], axis=1)
    td_ep = d["tac_dep_max_mm"][ep_mask]
    ax_gt.plot(t_ep, f_ep / (f_ep.max() + 1e-6), color="#ea580c", lw=2.0, label="Jaw Contact Force |F| (norm)")
    ax_gt.plot(t_ep, td_ep / (td_ep.max() + 1e-6), color="#0d9488", lw=2.0, linestyle="--", label="GelSight Peak Indentation (norm)")
    ax_gt.fill_between(t_ep, 0, np.clip((d["aud_hf_step"][ep_mask] - d["aud_hf_step"][ep_mask].min()) / (np.ptp(d["aud_hf_step"][ep_mask]) + 1e-6), 0, 1), color="#6366f1", alpha=0.22, label="High-Freq Acoustic Energy")
    ax_gt.set_title(f"A1. Physical Contact Events Along Episode {best_ep_idx:02d}", fontsize=10.5, fontweight="bold")
    ax_gt.set_ylabel("Normalized Physical Signal", fontsize=9); ax_gt.grid(True, alpha=0.28); ax_gt.legend(loc="upper left", fontsize=8, ncol=3)

    # Left bottom: AJIVE Joint vs 4 Modality-Unique Energies
    ax_aj = fig.add_subplot(gs[1, 0])
    ax_aj.plot(t_ep, e_joint_n, color="#334155", lw=2.2, linestyle=":", label=f"Joint Shared Subspace J (r={r_joint})")
    u_cols = ["#2563eb", "#0284c7", "#0d9488", "#9333ea"]
    u_lbls = ["Unique RGB (DINOv3)", "Unique 3D PC (Point-MAE)", "Unique Tactile (Sparsh-DINO)", "Unique Audio (AST)"]
    for idx_u in range(4):
        ax_aj.plot(t_ep, e_uniq_n[idx_u], color=u_cols[idx_u], lw=1.9, label=u_lbls[idx_u])
    ax_aj.set_title("A2. AJIVE Orthogonal Subspace Relay  (X_m = J_m + A_m,  J_m ⊥ A_m)", fontsize=10.5, fontweight="bold")
    ax_aj.set_xlabel("Episode Time [s]", fontsize=9.5); ax_aj.set_ylabel("Relative Subspace Energy ||A_m(t)||²", fontsize=9)
    ax_aj.grid(True, alpha=0.28); ax_aj.legend(loc="upper left", fontsize=7.8, ncol=2)

    # Middle column: Cumulative Effective Rank & Aggregate Physical World-State R² Scaling!
    stages_x = np.arange(1, 5)
    stage_lbls = ["1. RGB", "2. +3D PC", "3. +Tactile", "4. +Audio"]

    ax_er = fig.add_subplot(gs[0, 1])
    ax_er.plot(stages_x, er_nat, "-o", color="#0d9488", lw=2.4, markersize=7, label="Modality-Native Pretrained Suite")
    ax_er.plot(stages_x, er_sig, "--s", color="#dc2626", lw=2.0, markersize=6, label="Semantic/VLM Suite (SigLIP2-based)")
    ax_er.set_xticks(stages_x); ax_er.set_xticklabels(stage_lbls, fontsize=9)
    ax_er.set_ylabel("Joint Effective Rank", fontsize=9.2)
    ax_er.set_title("B1. Orthogonal Dimensionality Expansion", fontsize=10.5, fontweight="bold")
    ax_er.grid(True, alpha=0.3); ax_er.legend(fontsize=8)

    ax_sc = fig.add_subplot(gs[1, 1])
    ax_sc.plot(stages_x, r2_nat, "-o", color="#0d9488", lw=2.6, markersize=7.5, label="Modality-Native Pretrained Suite")
    ax_sc.plot(stages_x, r2_sig, "--s", color="#dc2626", lw=2.1, markersize=6.5, label="Semantic/VLM Suite (SigLIP2-based)")
    for idx_s, val in enumerate(r2_nat):
        ax_sc.annotate(f"{val:.2f}", (stages_x[idx_s], val + 0.025), ha="center", fontsize=8.8, fontweight="bold", color="#0f766e")
    ax_sc.set_xticks(stages_x); ax_sc.set_xticklabels(stage_lbls, fontsize=9)
    ax_sc.set_ylim(0.15, 1.02)
    ax_sc.set_xlabel("Cumulative Modalities Added", fontsize=9.5)
    ax_sc.set_ylabel("Mean Physical World-State R²", fontsize=9.2)
    ax_sc.set_title("B2. Observation Scaling Law (Physical Grounding)", fontsize=10.5, fontweight="bold")
    ax_sc.grid(True, alpha=0.3); ax_sc.legend(loc="lower right", fontsize=8)

    # Right column: Per-Physical-Quantity Breakdown Heatmap across the 4 Scaling Stages (Native Suite)
    ax_hm = fig.add_subplot(gs[:, 2])
    mat_t = np.array(tasks_nat).T  # (4 physical quantities, 4 modality stages)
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

    fig.savefig(args.out / "fig7_jive_pid_multimodal_scaling.png", bbox_inches="tight", dpi=260)
    plt.close(fig)
    print("Saved fig7_jive_pid_multimodal_scaling.png")

    summary_part2 = {
        "encoder_names": names_11,
        "cka_matrix": cka_mat.tolist(),
        "mnn_k15_matrix": mnn_mat.tolist(),
        "contact_asymmetric_r2_4x4": asym_r2.tolist(),
        "cca_tactile": {
            "rhos": cca_tac["rhos"].tolist(),
            "shared_depth_r2": r2_tac_shared,
            "sparsh_unique_depth_r2": r2_tac_sp_uniq,
            "dinov3_unique_depth_r2": r2_tac_dv_uniq,
        },
        "cca_pointcloud": {
            "rhos": cca_pc["rhos"].tolist(),
            "shared_xyz_r2": r2_pc_shared,
            "pointmae_unique_xyz_r2": r2_pc_pm_uniq,
            "lifted_dinov3_unique_xyz_r2": r2_pc_dv_uniq,
        },
        "ajive_scaling_ladder": {
            "joint_rank": r_joint,
            "native_eff_rank": er_nat,
            "native_mean_r2": r2_nat,
            "native_task_matrix": mat_t.tolist(),
            "siglip_eff_rank": er_sig,
            "siglip_mean_r2": r2_sig,
        },
    }
    (args.out / "summary_part2_multimodal_complementarity.json").write_text(json.dumps(summary_part2, indent=2))
    print("PART2_MULTIMODAL_COMPLEMENTARITY_COMPLETE")


if __name__ == "__main__":
    main()
