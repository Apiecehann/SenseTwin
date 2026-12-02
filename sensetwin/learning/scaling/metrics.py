"""Mathematical operators for Multimodal Encoder Probing & Observation Scaling Laws.

Implements:
  - Von Neumann Spectral Entropy Effective Rank (`effective_rank`) & Mean-Centered SVD (`subspace_svd`)
  - Centered Frobenius HSIC Linear CKA (`linear_cka`) & Platonic Mutual k-NN (`mutual_knn`)
  - Regularized Ridge Physical Grounding Probes (`ridge_probe_r2`, `cross_modal_probe_r2`)
  - Regularized Canonical Correlation Analysis (`cca_shared_unique`) separating Shared vs. Unique Subspaces
  - Angle-based Joint and Individual Variation Explained (`ajive_decomposition`: `X_m = J_m + A_m, J_m ⊥ A_m`)
  - Cumulative 4-Modality Observation Scaling Ladder (`evaluate_scaling_ladder`: RGB -> +3D -> +Tactile -> +Audio)
  - Spatiotemporal Static-Background Flicker Leakage (`spatiotemporal_leakage_ratio`)
"""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np
import torch
import torch.nn.functional as F


def _as_2d_float(x: torch.Tensor | np.ndarray) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float32)
    if t.ndim == 1:
        t = t.unsqueeze(1)
    elif t.ndim > 2:
        t = t.reshape(t.shape[0], -1)
    return t


def effective_rank(X: torch.Tensor | np.ndarray) -> float:
    """Compute Roy & Vetterli (2007) spectral-entropy effective rank of mean-centered features `(N, D)`."""
    Xt = _as_2d_float(X)
    Xc = Xt - Xt.mean(dim=0, keepdim=True)
    svals = torch.linalg.svdvals(Xc.to(torch.float64)).cpu().numpy()
    total = float(svals.sum())
    if total <= 1e-12:
        return 0.0
    p = svals / total
    return float(np.exp(-np.sum(p * np.log(p + 1e-12))))


def subspace_svd(X: torch.Tensor | np.ndarray, k: int = 5) -> dict[str, Any]:
    """Mean-centered SVD `X - X_bar = U Sigma V^T` returning top-k projections, basis, and explained variance."""
    Xt = _as_2d_float(X)
    mean = Xt.mean(dim=0, keepdim=True)
    Xc = (Xt - mean).to(torch.float64)
    U, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
    kk = min(int(k), S.shape[0])
    var = S ** 2
    var_ratio = (var / (var.sum() + 1e-12)).cpu().numpy()
    V_top = Vt[:kk].T.to(torch.float32)
    proj = (Xt - mean) @ V_top
    p_s = (S / (S.sum() + 1e-12)).cpu().numpy()
    eff_r = float(np.exp(-np.sum(p_s * np.log(p_s + 1e-12))))
    return {
        "mean": mean.squeeze(0),
        "singular_values": S.to(torch.float32),
        "basis_top_k": V_top,
        "projections_top_k": proj,
        "top_k_variance_ratio": float(var_ratio[:kk].sum()),
        "effective_rank": eff_r,
    }


def top_pcs(X: torch.Tensor | np.ndarray, k: int = 32, *, fit_idx: int | None = None) -> torch.Tensor:
    """Project `X` onto top-k principal components; when `fit_idx` is set, fit mean & basis strictly on `X[:fit_idx]`."""
    Xt = _as_2d_float(X)
    X_fit = Xt[:fit_idx] if (fit_idx is not None and 2 <= fit_idx < Xt.shape[0]) else Xt
    mean = X_fit.mean(dim=0, keepdim=True)
    Xf_c = X_fit - mean
    cov = (Xf_c.T @ Xf_c) / max(1, Xf_c.shape[0] - 1)
    _, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    V = eigvecs.flip(1)[:, : min(int(k), Xt.shape[1])].to(torch.float32)
    return (Xt - mean) @ V


def linear_cka(X: torch.Tensor | np.ndarray, Y: torch.Tensor | np.ndarray) -> float:
    """Centered Linear CKA in `[0, 1]` invariant to orthogonal transforms and isotropic scaling."""
    Xt = _as_2d_float(X)
    Yt = _as_2d_float(Y).to(Xt.device)
    Xc = Xt - Xt.mean(dim=0, keepdim=True)
    Yc = Yt - Yt.mean(dim=0, keepdim=True)
    Xc = Xc / (torch.linalg.norm(Xc) + 1e-8)
    Yc = Yc / (torch.linalg.norm(Yc) + 1e-8)
    hsic_xy = torch.linalg.norm(Yc.T @ Xc, ord="fro") ** 2
    hsic_xx = torch.linalg.norm(Xc.T @ Xc, ord="fro")
    hsic_yy = torch.linalg.norm(Yc.T @ Yc, ord="fro")
    return float(torch.clamp(hsic_xy / (hsic_xx * hsic_yy + 1e-12), 0.0, 1.0).item())


def mutual_knn(X: torch.Tensor | np.ndarray, Y: torch.Tensor | np.ndarray, k: int = 15) -> float:
    """Platonic Representation Hypothesis Mutual k-NN neighborhood overlap in `[0, 1]`."""
    Xt = _as_2d_float(X)
    Yt = _as_2d_float(Y).to(Xt.device)
    n = Xt.shape[0]
    kk = max(1, min(int(k), n - 1))
    Xn = F.normalize(Xt - Xt.mean(dim=0, keepdim=True), dim=-1)
    Yn = F.normalize(Yt - Yt.mean(dim=0, keepdim=True), dim=-1)
    sx = Xn @ Xn.T
    sy = Yn @ Yn.T
    diag = torch.arange(n, device=Xt.device)
    sx[diag, diag] = -1e9
    sy[diag, diag] = -1e9
    nx = torch.topk(sx, k=kk, dim=-1).indices
    ny = torch.topk(sy, k=kk, dim=-1).indices
    mx = torch.zeros((n, n), dtype=torch.bool, device=Xt.device)
    my = torch.zeros((n, n), dtype=torch.bool, device=Xt.device)
    mx.scatter_(1, nx, True)
    my.scatter_(1, ny, True)
    return float((mx & my).sum(dim=-1).float().mean().item() / float(kk))


def ridge_probe_r2(
    X_src: torch.Tensor | np.ndarray,
    Y_true: torch.Tensor | np.ndarray,
    split_idx: int,
    lam: float = 10.0,
) -> float:
    """Held-out Ridge regression R² in `[0, 1]` from `X_src` `(N, D)` onto physical state `Y_true` `(N, P)`."""
    Xt = _as_2d_float(X_src)
    Yt = _as_2d_float(Y_true).to(Xt.device)
    Z = torch.cat([Xt, torch.ones(Xt.shape[0], 1, device=Xt.device)], dim=1)
    Z_tr, Z_te = Z[:split_idx], Z[split_idx:]
    Y_tr, Y_te = Yt[:split_idx], Yt[split_idx:]
    reg = float(lam) * torch.eye(Z.shape[1], device=Xt.device)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ Y_tr)
    pred = Z_te @ W
    ss_res = ((Y_te - pred) ** 2).sum()
    ss_tot = ((Y_te - Y_te.mean(dim=0, keepdim=True)) ** 2).sum() + 1e-8
    return float(torch.clamp(1.0 - ss_res / ss_tot, 0.0, 1.0).item())


def cross_modal_probe_r2(
    X_src: torch.Tensor | np.ndarray,
    Y_tgt: torch.Tensor | np.ndarray,
    split_idx: int,
    k_src: int = 32,
    k_tgt: int = 12,
    lam: float = 15.0,
) -> float:
    Xs = top_pcs(X_src, k=k_src, fit_idx=split_idx)
    Yt = top_pcs(Y_tgt, k=k_tgt, fit_idx=split_idx).to(Xs.device)
    return ridge_probe_r2(Xs, Yt, split_idx=split_idx, lam=lam)


def cca_shared_unique(
    X_all: torch.Tensor | np.ndarray,
    Y_all: torch.Tensor | np.ndarray,
    n_shared: int = 4,
    reg_eps: float = 1e-2,
) -> dict[str, Any]:
    """Regularized CCA decomposing `(X, Y)` into shared canonical subspaces and strictly orthogonal unique residuals."""
    Xt = _as_2d_float(X_all)
    Yt = _as_2d_float(Y_all).to(Xt.device)
    mx = Xt.mean(dim=0, keepdim=True)
    my = Yt.mean(dim=0, keepdim=True)
    Xc = (Xt - mx).to(torch.float64)
    Yc = (Yt - my).to(torch.float64)
    denom = float(max(1, Xc.shape[0] - 1))

    Sxx = (Xc.T @ Xc) / denom
    Syy = (Yc.T @ Yc) / denom
    Sxy = (Xc.T @ Yc) / denom

    ex, vx = torch.linalg.eigh(Sxx)
    ey, vy = torch.linalg.eigh(Syy)
    rx = reg_eps * max(1e-8, float(ex.max().item()))
    ry = reg_eps * max(1e-8, float(ey.max().item()))
    Sxx_inv_sqrt = vx @ torch.diag(1.0 / torch.sqrt(torch.clamp(ex, min=0.0) + rx)) @ vx.T
    Syy_inv_sqrt = vy @ torch.diag(1.0 / torch.sqrt(torch.clamp(ey, min=0.0) + ry)) @ vy.T

    P, rhos, Qt = torch.linalg.svd(Sxx_inv_sqrt @ Sxy @ Syy_inv_sqrt, full_matrices=False)
    Q = Qt.T
    ns = min(int(n_shared), P.shape[1])

    Wx_sh = (Sxx_inv_sqrt @ P[:, :ns]).to(torch.float32)
    Wy_sh = (Syy_inv_sqrt @ Q[:, :ns]).to(torch.float32)

    Xc32 = Xc.to(torch.float32)
    Yc32 = Yc.to(torch.float32)
    Ux = torch.linalg.qr(Xc32 @ Wx_sh, mode="reduced")[0]
    Uy = torch.linalg.qr(Yc32 @ Wy_sh, mode="reduced")[0]
    U_joint = torch.linalg.qr(torch.cat([Ux, Uy], dim=1), mode="reduced")[0]

    X_res = Xc32 - U_joint @ (U_joint.T @ Xc32)
    Y_res = Yc32 - U_joint @ (U_joint.T @ Yc32)

    _, vx_u = torch.linalg.eigh((X_res.T @ X_res).to(torch.float64))
    _, vy_u = torch.linalg.eigh((Y_res.T @ Y_res).to(torch.float64))
    ku_x = min(4, vx_u.shape[1])
    ku_y = min(4, vy_u.shape[1])
    Vx_uniq = vx_u.flip(1)[:, :ku_x].to(torch.float32)
    Vy_uniq = vy_u.flip(1)[:, :ku_y].to(torch.float32)

    return {
        "rhos": rhos[:ns].cpu().numpy(),
        "Wx_sh": Wx_sh,
        "Wy_sh": Wy_sh,
        "Vx_uniq": Vx_uniq,
        "Vy_uniq": Vy_uniq,
        "X_shared_scores": Xc32 @ Wx_sh,
        "Y_shared_scores": Yc32 @ Wy_sh,
        "X_unique_scores": X_res @ Vx_uniq,
        "Y_unique_scores": Y_res @ Vy_uniq,
        "X_unique_residual": X_res,
        "Y_unique_residual": Y_res,
    }


def ajive_decomposition(
    modality_blocks: Sequence[torch.Tensor | np.ndarray],
    *,
    indiv_rank: int = 12,
    sv_threshold_sq: float = 1.35,
) -> dict[str, Any]:
    """AJIVE decomposition `X_m = J_m + A_m` with `J_m^T A_m = 0` across M synchronized modalities."""
    normed = []
    for blk in modality_blocks:
        bt = _as_2d_float(blk)
        bt = bt - bt.mean(dim=0, keepdim=True)
        normed.append(bt / (torch.linalg.norm(bt) + 1e-8))

    u_list = []
    for bt in normed:
        u_m = torch.linalg.svd(bt.to(torch.float64), full_matrices=False)[0]
        u_list.append(u_m[:, : min(int(indiv_rank), u_m.shape[1])])

    m_cat = torch.cat(u_list, dim=1)
    u_joint, s_joint, _ = torch.linalg.svd(m_cat, full_matrices=False)
    n_above = int((s_joint ** 2 > float(sv_threshold_sq)).sum().item())
    r_joint = max(1, min(6, n_above if n_above > 0 else 2))
    uj = u_joint[:, :r_joint].to(torch.float32)

    p_joint = uj @ uj.T
    j_blocks = [p_joint @ bt for bt in normed]
    a_blocks = [bt - jb for bt, jb in zip(normed, j_blocks)]

    max_ortho_err = max(
        float(torch.linalg.norm(jb.T @ ab).item()) for jb, ab in zip(j_blocks, a_blocks)
    )
    return {
        "joint_rank": r_joint,
        "joint_basis": uj,
        "joint_blocks": j_blocks,
        "unique_blocks": a_blocks,
        "joint_singular_values": s_joint.cpu().numpy(),
        "max_orthogonality_error": max_ortho_err,
    }


def evaluate_scaling_ladder(
    modality_blocks: Sequence[torch.Tensor | np.ndarray],
    gt_targets: Sequence[tuple[str, torch.Tensor | np.ndarray]],
    split_idx: int,
    *,
    lam: float = 15.0,
) -> dict[str, Any]:
    """Evaluate cumulative Observation Scaling Law (`1..M` modalities added sequentially)."""
    blocks = [_as_2d_float(b) for b in modality_blocks]
    dev = blocks[0].device
    targets = [(name, _as_2d_float(y).to(dev)) for name, y in gt_targets]

    eff_ranks: list[float] = []
    mean_r2s: list[float] = []
    stage_task_r2: list[list[float]] = []

    for m_cnt in range(1, len(blocks) + 1):
        z_cum = torch.cat([b / (b.std() + 1e-8) for b in blocks[:m_cnt]], dim=1)
        eff_ranks.append(effective_rank(z_cum))
        scores = [ridge_probe_r2(z_cum, yt, split_idx=split_idx, lam=lam) for _, yt in targets]
        stage_task_r2.append(scores)
        mean_r2s.append(float(np.mean(scores)))

    return {
        "num_stages": len(blocks),
        "target_names": [t[0] for t in targets],
        "effective_ranks": eff_ranks,
        "mean_r2": mean_r2s,
        "task_r2_matrix": np.asarray(stage_task_r2, dtype=np.float32).T.tolist(),  # (num_targets, num_stages)
    }


def spatiotemporal_leakage_ratio(
    patch_tokens_t: torch.Tensor | np.ndarray,
    fg_mask: torch.Tensor | np.ndarray,
) -> float:
    """Ratio of static-background change `||x(t)-x(0)||` to foreground-object change (lower = cleaner grounding)."""
    xt = torch.as_tensor(patch_tokens_t, dtype=torch.float32)  # (T, H, W, D)
    delta = torch.linalg.norm(xt[1:] - xt[0:1], dim=-1)        # (T-1, H, W)
    fg = torch.as_tensor(fg_mask, dtype=torch.bool, device=xt.device)
    if fg.ndim == 2:
        fg = fg.unsqueeze(0).expand_as(delta)
    bg = ~fg
    fg_mean = float(delta[fg].mean().item()) if fg.any() else 1e-6
    bg_mean = float(delta[bg].mean().item()) if bg.any() else 0.0
    return float(bg_mean / max(fg_mean, 1e-6))
