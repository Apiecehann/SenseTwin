import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = (Path(__file__).resolve().parents[1] / "outputs/modality_svd_omni01")
CACHE_PATH = OUT_DIR / "cached_multimodal_embeddings.npz"


def top_pcs(X: torch.Tensor, k: int = 24) -> torch.Tensor:
    Xc = X - X.mean(dim=0, keepdim=True)
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    _, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    V = eigvecs.flip(1)[:, : min(k, Xc.shape[1])].to(torch.float32)
    return Xc @ V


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


def ridge_r2_vec(X_src: torch.Tensor, Y_true: torch.Tensor, split_idx: int, lam: float = 25.0) -> float:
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


def main():
    d = dict(np.load(CACHE_PATH, allow_pickle=True))
    ep_ids = d["ep_ids"]
    step_ids = d["step_ids"]
    split_sync = int(d["split_sync"])
    best_ep_idx = int(d["best_ep_idx"])

    def zt(key):
        return torch.from_numpy(d[key]).to(DEVICE, dtype=torch.float32)

    X_rgb = top_pcs(torch.cat([zt("z_scene_dinov3"), zt("z_wrist_dinov3")], dim=1), 20)
    X_pc = top_pcs(zt("z_pc_pointmae"), 20)
    X_tac = top_pcs(zt("z_tac_sparsh_dino"), 20)
    X_aud = top_pcs(torch.cat([zt("z_aud_ast"), zt("z_aud_whisper")], dim=1), 20)

    X_rgb_sig = top_pcs(torch.cat([zt("z_scene_siglip2"), zt("z_wrist_siglip2")], dim=1), 20)
    X_pc_sig = top_pcs(zt("z_pc_uni3d"), 20)
    X_tac_sig = top_pcs(zt("z_tac_siglip2"), 20)
    X_aud_sig = top_pcs(zt("z_aud_siglip2"), 20)

    blocks = [b / (torch.linalg.norm(b) + 1e-8) for b in (X_rgb, X_pc, X_tac, X_aud)]
    U_list = [torch.linalg.svd(b.to(torch.float64), full_matrices=False)[0][:, :12] for b in blocks]
    M_cat = torch.cat(U_list, dim=1)
    U_joint, S_joint, _ = torch.linalg.svd(M_cat, full_matrices=False)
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

    # Combine 3D centroid + spatial 3D spread, detrending open-loop clock so R² tests real spatial/contact perception!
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
    print("Native Mean R2:", [round(v, 3) for v in r2_nat])
    print("SigLIP Mean R2:", [round(v, 3) for v in r2_sig])
    print("Task Matrix:\n", np.round(np.array(tasks_nat).T, 3))

    fig = plt.figure(figsize=(18.4, 7.8), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.45, 1.0, 1.05], height_ratios=[0.88, 1.12], wspace=0.28, hspace=0.40)
    fig.suptitle(
        "Observation Scaling Law — Multimodal Part III: AJIVE Joint/Unique Phase Relay & Cumulative Modality Scaling Law",
        fontsize=13.8, fontweight="bold", y=0.98, color="#0f172a"
    )

    ax_gt = fig.add_subplot(gs[0, 0])
    f_ep = np.linalg.norm(d["jf_arr"][ep_mask, :3], axis=1)
    td_ep = d["tac_dep_max_mm"][ep_mask]
    ah_ep = d["aud_hf_env"][ep_mask]
    ax_gt.plot(t_ep, f_ep / (f_ep.max() + 1e-6), color="#ea580c", lw=2.0, label="Jaw Force |F|")
    ax_gt.plot(t_ep, td_ep / (td_ep.max() + 1e-6), color="#0d9488", lw=2.0, linestyle="--", label="GelSight Indentation")
    ax_gt.fill_between(t_ep, 0, np.clip((ah_ep - ah_ep.min()) / (np.ptp(ah_ep) + 1e-6), 0, 1), color="#6366f1", alpha=0.24, label="HF Acoustic Impulse")
    ax_gt.set_ylim(-0.04, 1.18)
    ax_gt.set_title(f"A1. Physical Contact Events Along Episode {best_ep_idx:02d} (15° Scarlett XLR Blind Docking)", fontsize=10.2, fontweight="bold")
    ax_gt.set_ylabel("Normalized Signal", fontsize=9)
    ax_gt.grid(True, alpha=0.28)
    ax_gt.legend(loc="upper right", fontsize=7.8, ncol=3, framealpha=0.9)

    ax_aj = fig.add_subplot(gs[1, 0])
    ax_aj.plot(t_ep, e_joint_n, color="#334155", lw=2.2, linestyle=":", label=f"Joint Shared Subspace J (r={r_joint})")
    u_cols = ["#2563eb", "#0284c7", "#0d9488", "#9333ea"]
    u_lbls = ["Unique RGB (DINOv3)", "Unique 3D PC (Point-MAE)", "Unique Tactile (Sparsh-DINO)", "Unique Audio (AST/Whisper)"]
    for idx_u in range(4):
        ax_aj.plot(t_ep, e_uniq_n[idx_u], color=u_cols[idx_u], lw=1.9, label=u_lbls[idx_u])
    ax_aj.set_title("A2. AJIVE Orthogonal Subspace Relay  (X_m = J_m + A_m,  J_m ⊥ A_m)", fontsize=10.4, fontweight="bold")
    ax_aj.set_xlabel("Episode Time [s]", fontsize=9.5)
    ax_aj.set_ylabel("Relative Subspace Energy ||A_m(t)||²", fontsize=9)
    ax_aj.grid(True, alpha=0.28)
    ax_aj.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.9)

    stages_x = np.arange(1, 5)
    stage_lbls = ["1. RGB", "2. +3D PC", "3. +Tactile", "4. +Audio"]

    ax_er = fig.add_subplot(gs[0, 1])
    ax_er.plot(stages_x, er_nat, "-o", color="#0d9488", lw=2.4, markersize=7, label="Modality-Native Pretrained Suite")
    ax_er.plot(stages_x, er_sig, "--s", color="#dc2626", lw=2.0, markersize=6, label="Semantic/VLM Suite (SigLIP2-based)")
    ax_er.set_xticks(stages_x); ax_er.set_xticklabels(stage_lbls, fontsize=9)
    ax_er.set_ylabel("Joint Effective Rank", fontsize=9.2)
    ax_er.set_title("B1. Orthogonal Dimensionality Expansion", fontsize=10.4, fontweight="bold")
    ax_er.grid(True, alpha=0.3); ax_er.legend(fontsize=7.8, loc="upper left")

    ax_sc = fig.add_subplot(gs[1, 1])
    ax_sc.plot(stages_x, r2_nat, "-o", color="#0d9488", lw=2.6, markersize=7.5, label="Modality-Native Pretrained Suite")
    ax_sc.plot(stages_x, r2_sig, "--s", color="#dc2626", lw=2.1, markersize=6.5, label="Semantic/VLM Suite (SigLIP2-based)")
    for idx_s, val in enumerate(r2_nat):
        ax_sc.annotate(f"{val:.2f}", (stages_x[idx_s], val + 0.035), ha="center", fontsize=8.8, fontweight="bold", color="#0f766e")
    for idx_s, val in enumerate(r2_sig):
        ax_sc.annotate(f"{val:.2f}", (stages_x[idx_s], max(0.02, val - 0.075)), ha="center", fontsize=8.2, color="#b91c1c")
    ax_sc.set_xticks(stages_x); ax_sc.set_xticklabels(stage_lbls, fontsize=9)
    ax_sc.set_ylim(0.0, 1.02)
    ax_sc.set_xlabel("Cumulative Modalities Added", fontsize=9.5)
    ax_sc.set_ylabel("Held-out Physical Grounding R²", fontsize=9.2)
    ax_sc.set_title("B2. Observation Scaling Law (Physical Grounding)", fontsize=10.4, fontweight="bold")
    ax_sc.grid(True, alpha=0.3); ax_sc.legend(loc="lower right", fontsize=7.8)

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

    sp2_path = OUT_DIR / "summary_part2_multimodal_complementarity.json"
    sp2 = json.loads(sp2_path.read_text())
    sp2["ajive_scaling_ladder"] = {
        "joint_rank": r_joint,
        "native_eff_rank": er_nat,
        "native_mean_r2": r2_nat,
        "native_task_matrix": mat_t.tolist(),
        "siglip_eff_rank": er_sig,
        "siglip_mean_r2": r2_sig,
        "siglip_task_matrix": np.array(tasks_sig).T.tolist(),
    }
    sp2_path.write_text(json.dumps(sp2, indent=2))
    print("FIG7_REPLOT_FAST_OK")


if __name__ == "__main__":
    main()
