import json
import math
import os
from pathlib import Path

os.environ["HF_HOME"] = "/root/gpufree-data/dzh/models/huggingface"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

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

OUT_DIR = (Path(__file__).resolve().parents[1] / "outputs/modality_svd_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)
HUB = (Path(__file__).resolve().parents[1] / "models/huggingface/hub")
H5_PATH = "/root/gpufree-data/dzh/outputs/lab_cubeplate_16demos/dataset/franka_robotiq_gelsight.h5"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- 1. Exact Frozen Pretrained Tactile & Vision Models ----------------

class SparshFourierPosEmbed(nn.Module):
    def __init__(self, num_bands: int = 192):
        super().__init__()
        self.register_buffer("frequency_bands", torch.ones(2, num_bands), persistent=True)

    def forward(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xx := xs, indexing="ij")
        # freq_bands: (2, 192)
        fb = self.frequency_bands.float()
        ang_y = math.pi * yy.unsqueeze(-1) * fb[0]  # (H, W, 192)
        ang_x = math.pi * xx.unsqueeze(-1) * fb[1]  # (H, W, 192)
        pe = torch.cat([torch.sin(ang_y), torch.cos(ang_y), torch.sin(ang_x), torch.cos(ang_x)], dim=-1)
        return pe.reshape(1, h * w, -1).to(dtype=dtype)


class SparshViTBase(nn.Module):
    """Exact architecture matching facebook/sparsh-dino-base and sparsh-mae-base safetensors."""
    def __init__(self, has_register: bool = True):
        super().__init__()
        base = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            in_chans=6,
            num_classes=0,
            init_values=1e-5,
        )
        self.patch_embed = base.patch_embed
        self.pos_embed = SparshFourierPosEmbed(192)
        self.has_register = has_register
        if has_register:
            self.register_tokens = nn.Parameter(torch.zeros(1, 1, 768))
        self.blocks = base.blocks
        self.norm = base.norm

    def forward_spatial(self, x6: torch.Tensor) -> torch.Tensor:
        # x6: (B, 6, 224, 224)
        B = x6.shape[0]
        x = self.patch_embed.proj(x6)  # (B, 768, 14, 14)
        gh, gw = x.shape[-2], x.shape[-1]
        x = x.flatten(2).transpose(1, 2)  # (B, 196, 768)
        x = x + self.pos_embed(gh, gw, x.device, x.dtype)
        if self.has_register:
            reg = self.register_tokens.expand(B, -1, -1)
            x = torch.cat([x, reg], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if self.has_register:
            x = x[:, : gh * gw, :]
        return x.reshape(B, gh, gw, -1)


def load_sparsh(variant: str) -> SparshViTBase:
    if variant == "dino":
        sf = next((HUB / "models--facebook--sparsh-dino-base").rglob("*.safetensors"))
        model = SparshViTBase(has_register=True)
    else:
        sf = next((HUB / "models--facebook--sparsh-mae-base").rglob("*.safetensors"))
        model = SparshViTBase(has_register=False)
    sd = load_file(str(sf))
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    return model.to(DEVICE).eval()


class AnyTouchViT(nn.Module):
    """Exact AnyTouch tactile encoder (CLIP ViT-L/14 + GelSight sensor tokens + touch_projection)."""
    def __init__(self, ckpt_path: Path):
        super().__init__()
        cfg = CLIPVisionConfig(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            image_size=224,
            patch_size=14,
            projection_dim=768,
        )
        clip_vis = CLIPVisionModel(cfg)
        self.touch_model = clip_vis.vision_model
        self.sensor_token = nn.Parameter(torch.zeros(10, 5, 1024))
        self.touch_projection = nn.Linear(1024, 768, bias=False)

        full_sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)["model"]
        tm_sd = {}
        for k, v in full_sd.items():
            if k.startswith("touch_mae_model.touch_model."):
                tm_sd[k.replace("touch_mae_model.touch_model.", "")] = v
        self.touch_model.load_state_dict(tm_sd, strict=True)
        self.sensor_token.data.copy_(full_sd["touch_mae_model.sensor_token"])
        self.touch_projection.weight.data.copy_(full_sd["touch_mae_model.touch_projection.weight"])

    def forward_spatial(self, rgb: torch.Tensor, sensor_id: int = 0) -> torch.Tensor:
        # rgb: (B, 3, 224, 224) normalized with CLIP mean/std
        B = rgb.shape[0]
        emb = self.touch_model.embeddings(rgb)  # (B, 1 + 256, 1024)
        sens = self.sensor_token[sensor_id].unsqueeze(0).expand(B, -1, -1).to(emb.dtype)
        hidden = torch.cat([emb[:, :1, :], sens, emb[:, 1:, :]], dim=1)  # (B, 1+5+256, 1024)
        hidden = self.touch_model.pre_layrnorm(hidden)
        hidden = self.touch_model.encoder(inputs_embeds=hidden).last_hidden_state
        hidden = self.touch_model.post_layernorm(hidden)
        spatial = hidden[:, 6:, :]  # (B, 256, 1024) -> 16x16
        proj = self.touch_projection(spatial)  # (B, 256, 768)
        return proj.reshape(B, 16, 16, 768)


class TimmViTSpatial(nn.Module):
    def __init__(self, model_name: str, cache_dir: str):
        super().__init__()
        try:
            self.model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True, cache_dir=cache_dir)
        except TypeError:
            self.model = timm.create_model(model_name, pretrained=True, num_classes=0, cache_dir=cache_dir)
        cfg = timm.data.resolve_model_data_config(self.model)
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        self.num_prefix = int(getattr(self.model, "num_prefix_tokens", 0))

    def forward_spatial(self, rgb_01: torch.Tensor) -> torch.Tensor:
        # rgb_01: (B, 3, 224, 224) in [0, 1]
        mean = self.mean.to(rgb_01.device, rgb_01.dtype)
        std = self.std.to(rgb_01.device, rgb_01.dtype)
        x = (rgb_01 - mean) / std
        feats = self.model.forward_features(x)
        if feats.ndim == 4:
            if feats.shape[1] > feats.shape[-1]:
                feats = feats.permute(0, 2, 3, 1).contiguous()
            return feats
        spatial = feats[:, self.num_prefix :, :]
        B, N, D = spatial.shape
        g = int(round(math.sqrt(N)))
        return spatial.reshape(B, g, g, D)


# ---------------- 2. SVD Subspace & Probe Math ----------------

def compute_svd_and_metrics(tokens_all: np.ndarray, forces_all: np.ndarray | None = None, depth_maps: np.ndarray | None = None):
    """
    tokens_all: (N_frames, g, g, D) float32
    Returns mean_vec (D,), V_top5 (D, 5), singular_vals, eff_rank, force_r2, depth_r2
    """
    N, g, _, D = tokens_all.shape
    X = torch.from_numpy(tokens_all.reshape(-1, D)).to(DEVICE, dtype=torch.float32)
    mean_vec = X.mean(dim=0, keepdim=True)
    Xc = X - mean_vec
    # Exact covariance eigendecomposition Xc^T Xc = V S^2 V^T (exact & super fast for D<=1024!)
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    eigvals = torch.clamp(eigvals.flip(0), min=1e-12)
    V = eigvecs.flip(1).to(torch.float32)  # (D, D)
    svals = torch.sqrt(eigvals).cpu().numpy()

    # Deterministic sign convention: orient each v_k so the central region or max-abs projection is positive
    proj5 = (Xc @ V[:, :5]).reshape(N, g, g, 5)
    for k in range(5):
        if proj5[:, g//4:3*g//4, g//4:3*g//4, k].mean().item() < 0:
            V[:, k] *= -1.0

    p = svals / (svals.sum() + 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    var_top5 = float((eigvals[:5].sum() / eigvals.sum()).item() * 100.0)

    force_r2 = None
    depth_r2 = None
    if forces_all is not None:
        # Pool spatial tokens (mean + max -> 2D, projected to top-32 PCs to prevent dim bias) for ridge probe to 6D force
        feat_frame = torch.from_numpy(tokens_all).to(DEVICE, dtype=torch.float32) - mean_vec.view(1, 1, 1, D)
        z_mean = feat_frame.mean(dim=(1, 2)) @ V[:, :32]
        z_max = feat_frame.amax(dim=(1, 2)) @ V[:, :32]
        Z = torch.cat([z_mean, z_max, torch.ones(N, 1, device=DEVICE)], dim=1)  # (N, 65)
        Y = torch.from_numpy(forces_all).to(DEVICE, dtype=torch.float32)  # (N, 6)
        # Episode-level split: first 11 eps train, last 3 eps test (~80/20)
        split = int(0.78 * N)
        Z_tr, Z_te = Z[:split], Z[split:]
        Y_tr, Y_te = Y[:split], Y[split:]
        reg = 10.0 * torch.eye(Z.shape[1], device=DEVICE)
        reg[-1, -1] = 0.0
        W = torch.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ Y_tr)
        pred = Z_te @ W
        ss_res = ((Y_te - pred) ** 2).sum(dim=0)
        ss_tot = ((Y_te - Y_te.mean(dim=0, keepdim=True)) ** 2).sum(dim=0) + 1e-8
        # R2 on 3D force vector (Fx, Fy, Fz)
        force_r2 = float(torch.clamp(1.0 - ss_res[:3].sum() / ss_tot[:3].sum(), -1.0, 1.0).item())

    if depth_maps is not None:
        # Per-patch linear probe from patch token (N, g, g, D) -> resized ground-truth indentation depth (N, g, g, 1)
        dm = torch.from_numpy(depth_maps).to(DEVICE, dtype=torch.float32).unsqueeze(1)  # (N, 1, 64, 64)
        dm_g = F.interpolate(dm, size=(g, g), mode="area").permute(0, 2, 3, 1).reshape(-1, 1) * 1000.0  # mm
        Xp = torch.cat([Xc @ V[:, :64], torch.ones(Xc.shape[0], 1, device=DEVICE)], dim=1)
        split_p = int(0.78 * Xp.shape[0])
        X_tr, X_te = Xp[:split_p], Xp[split_p:]
        D_tr, D_te = dm_g[:split_p], dm_g[split_p:]
        reg = 10.0 * torch.eye(Xp.shape[1], device=DEVICE)
        reg[-1, -1] = 0.0
        Wd = torch.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ D_tr)
        pred_d = X_te @ Wd
        ss_res = ((D_te - pred_d) ** 2).sum()
        ss_tot = ((D_te - D_te.mean()) ** 2).sum() + 1e-8
        depth_r2 = float(torch.clamp(1.0 - ss_res / ss_tot, -1.0, 1.0).item())

    return {
        "mean": mean_vec.squeeze(0).cpu().numpy(),
        "V5": V[:, :5].cpu().numpy(),
        "svals": svals[:64].tolist(),
        "eff_rank": eff_rank,
        "var_top5_pct": var_top5,
        "force_r2": force_r2,
        "depth_r2": depth_r2,
    }


def project_frame(tokens_1: np.ndarray, mean: np.ndarray, V5: np.ndarray) -> np.ndarray:
    # tokens_1: (g, g, D) -> (g, g, 5)
    c = tokens_1 - mean.reshape(1, 1, -1)
    return np.einsum("ijd,dk->ijk", c, V5)


# ---------------- 3. Load Dataset & Run Extraction ----------------

print("Loading 14 multimodal episodes from HDF5...")
scene_list, wrist_list = [], []
tac_cur_list, tac_prev_list, tac_bg_list = [], [], []
tac_depth_list, force_list = [], []
target_ep_idx = 4
target_frame_in_ep = 202  # peak grasp deformation in episode_0004
target_contact_global_idx = None
target_rgb_global_idx = None

rgb_cursor = 0
tac_cursor = 0

with h5py.File(H5_PATH, "r") as f:
    for ep_i in range(14):
        ep = f[f"episode_{ep_i:04d}"]
        T = ep["action"].shape[0]
        sc = ep["observation.images.scene"][:]
        wr = ep["observation.images.wrist"][:]
        tl = ep["observation.sensors/tactile:pad_left/values"][:]
        td = ep["observation.sensors/tactile_depth:pad_left/values"][..., 0]
        jf = ep["observation.sensors/force:jaw_6d/values"][:]

        # Subsample RGB every 3 frames across 14 episodes (~1260 frames) + ensure target frame included
        idx_rgb = sorted(set(range(0, T, 3)) | ({target_frame_in_ep} if ep_i == target_ep_idx else set()))
        for t in idx_rgb:
            if ep_i == target_ep_idx and t == target_frame_in_ep:
                target_rgb_global_idx = rgb_cursor
            scene_list.append(sc[t])
            wrist_list.append(wr[t])
            rgb_cursor += 1

        # For tactile: gather all contact frames (td.max > 0.15mm or F > 0.8N) + a few baseline frames
        f_mag = np.linalg.norm(jf[:, :3], axis=1)
        d_max = td.max(axis=(1, 2)) * 1000.0
        for t in range(T):
            is_target = (ep_i == target_ep_idx and t == target_frame_in_ep)
            if d_max[t] > 0.15 or f_mag[t] > 0.8 or (t % 25 == 0) or is_target:
                if is_target:
                    target_contact_global_idx = tac_cursor
                t_prev = max(0, t - 5)
                tac_cur_list.append(tl[t])
                tac_prev_list.append(tl[t_prev])
                tac_bg_list.append(tl[0])
                tac_depth_list.append(td[t])
                force_list.append(jf[t])
                tac_cursor += 1

scene_arr = np.stack(scene_list, axis=0)      # (N_rgb, 120, 160, 3)
wrist_arr = np.stack(wrist_list, axis=0)      # (N_rgb, 120, 160, 3)
tac_cur = np.stack(tac_cur_list, axis=0)      # (N_tac, 64, 64, 3)
tac_prev = np.stack(tac_prev_list, axis=0)
tac_bg = np.stack(tac_bg_list, axis=0)
tac_depth = np.stack(tac_depth_list, axis=0)  # (N_tac, 64, 64)
forces = np.stack(force_list, axis=0)         # (N_tac, 6)

print(f"Collected N_rgb={len(scene_arr)} (target={target_rgb_global_idx}), N_tac={len(tac_cur)} (target={target_contact_global_idx})")

# Load models
print("Loading DINOv3 & SigLIP2...")
dinov3 = TimmViTSpatial("vit_base_patch16_dinov3.lvd1689m", "/root/gpufree-data/dzh/models/huggingface/hub").to(DEVICE).eval()
siglip2 = TimmViTSpatial("vit_base_patch16_siglip_224.v2_webli", "/root/gpufree-data/dzh/models/huggingface/hub").to(DEVICE).eval()

print("Loading Sparsh-DINO, Sparsh-MAE, and AnyTouch...")
sparsh_dino = load_sparsh("dino")
sparsh_mae = load_sparsh("mae")
anytouch_ckpt = next((HUB / "models--sxx1012--anytouchcheckpoint").rglob("checkpoint.pth"))
anytouch = AnyTouchViT(anytouch_ckpt).to(DEVICE).eval()


@torch.no_grad()
def run_batched_rgb(model: TimmViTSpatial, imgs_uint8: np.ndarray, bs: int = 64) -> np.ndarray:
    outs = []
    for i in range(0, len(imgs_uint8), bs):
        b = torch.from_numpy(imgs_uint8[i : i + bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
        b = F.interpolate(b, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sp = model.forward_spatial(b).float()
        outs.append(sp.cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def run_batched_sparsh(model: SparshViTBase, cur_u8: np.ndarray, prev_u8: np.ndarray, bg_u8: np.ndarray, bs: int = 64) -> np.ndarray:
    outs = []
    for i in range(0, len(cur_u8), bs):
        c = torch.from_numpy(cur_u8[i : i + bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
        p = torch.from_numpy(prev_u8[i : i + bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
        bg = torch.from_numpy(bg_u8[i : i + bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
        # Sparsh official background subtraction + 6-ch concat + standardization
        dc = torch.clamp((c - bg) + 0.5, 0.0, 1.0)
        dp = torch.clamp((p - bg) + 0.5, 0.0, 1.0)
        x6 = torch.cat([dc, dp], dim=1)
        x6 = F.interpolate(x6, size=(224, 224), mode="bilinear", align_corners=False)
        x6 = (x6 - 0.5) / 0.25
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sp = model.forward_spatial(x6).float()
        outs.append(sp.cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def run_batched_anytouch(model: AnyTouchViT, cur_u8: np.ndarray, bg_u8: np.ndarray, bs: int = 64) -> np.ndarray:
    clip_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEVICE).view(1, 3, 1, 1)
    clip_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEVICE).view(1, 3, 1, 1)
    outs = []
    for i in range(0, len(cur_u8), bs):
        c = torch.from_numpy(cur_u8[i : i + bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
        c = F.interpolate(c, size=(224, 224), mode="bilinear", align_corners=False)
        x = (c - clip_mean) / clip_std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sp = model.forward_spatial(x, sensor_id=0).float()
        outs.append(sp.cpu().numpy())
    return np.concatenate(outs, axis=0)


# --- Extract RGB Vision SVD ---
print("Computing RGB Scene & Wrist SVD for DINOv3 vs SigLIP2...")
rgb_summary = {}
rgb_projs = {}
for view_name, arr in [("scene", scene_arr), ("wrist", wrist_arr)]:
    for enc_name, enc in [("DINOv3", dinov3), ("SigLIP2", siglip2)]:
        toks = run_batched_rgb(enc, arr)
        res = compute_svd_and_metrics(toks)
        key = f"{view_name}_{enc_name}"
        rgb_summary[key] = {k: v for k, v in res.items() if k not in ("mean", "V5")}
        rgb_projs[key] = project_frame(toks[target_rgb_global_idx], res["mean"], res["V5"])
        print(f"  [{key}] g={toks.shape[1]}, d={toks.shape[-1]} | EffRank={res['eff_rank']:.1f} | Top5Var={res['var_top5_pct']:.1f}%")

# --- Extract GelSight Tactile SVD ---
print("Computing GelSight Tactile SVD across 5 Frozen Encoders...")
tac_models = [
    ("Sparsh-DINO (Tactile SSL)", lambda: run_batched_sparsh(sparsh_dino, tac_cur, tac_prev, tac_bg)),
    ("Sparsh-MAE (Tactile MAE)", lambda: run_batched_sparsh(sparsh_mae, tac_cur, tac_prev, tac_bg)),
    ("AnyTouch (Multi-Tactile ViT)", lambda: run_batched_anytouch(anytouch, tac_cur, tac_bg)),
    ("DINOv3 (Generic 2D Vision)", lambda: run_batched_rgb(dinov3, tac_cur)),
    ("SigLIP2 (Generic VLM Vision)", lambda: run_batched_rgb(siglip2, tac_cur)),
]

tac_summary = {}
tac_projs = {}
for label, fn in tac_models:
    toks = fn()
    res = compute_svd_and_metrics(toks, forces_all=forces, depth_maps=tac_depth)
    tac_summary[label] = {
        "grid": int(toks.shape[1]),
        "dim": int(toks.shape[-1]),
        "eff_rank": res["eff_rank"],
        "var_top5_pct": res["var_top5_pct"],
        "force_r2": res["force_r2"],
        "depth_r2": res["depth_r2"],
        "svals": res["svals"],
    }
    tac_projs[label] = project_frame(toks[target_contact_global_idx], res["mean"], res["V5"])
    print(
        f"  [{label}] g={toks.shape[1]}, d={toks.shape[-1]} | "
        f"EffRank={res['eff_rank']:.1f} | Force_R2={res['force_r2']:.3f} | Depth_R2={res['depth_r2']:.3f}"
    )


# ---------------- 4. Publication-Grade Plotting (Screenshot Style!) ----------------

def plot_eigen_panel(ax, grid_2d: np.ndarray):
    vmax = np.percentile(np.abs(grid_2d), 97) + 1e-6
    ax.imshow(grid_2d, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#cbd5e1")
        sp.set_linewidth(0.8)


# --- FIGURE 1: RGB Vision Anchor (DINOv3 vs SigLIP2 on Scene & Wrist) ---
fig = plt.figure(figsize=(15.5, 8.2), dpi=260, facecolor="white")
gs = gridspec.GridSpec(4, 7, width_ratios=[1.45, 0.12, 1, 1, 1, 1, 1], wspace=0.14, hspace=0.34)

fig.suptitle(
    "Observation Scaling Law — Part I: 2D RGB Vision Backbone Spatial Subspace  (X − X̄ = U Σ Vᵀ, Frozen Weights)",
    fontsize=14, fontweight="bold", y=0.97, color="#0f172a"
)

# Left observations
ax_sc = fig.add_subplot(gs[0:2, 0])
ax_sc.imshow(scene_arr[target_rgb_global_idx])
ax_sc.set_title("Third-Person Scene (D455)\nEpisode 04 · Grasp Frame t=202", fontsize=10.5, fontweight="bold")
ax_sc.axis("off")

ax_wr = fig.add_subplot(gs[2:4, 0])
ax_wr.imshow(wrist_arr[target_rgb_global_idx])
ax_wr.set_title("Wrist Camera (D405)\nClose-Range Contact View t=202", fontsize=10.5, fontweight="bold")
ax_wr.axis("off")

rows_rgb = [
    ("scene_DINOv3", "Scene · DINOv3  (g=14, d=768)"),
    ("scene_SigLIP2", "Scene · SigLIP2  (g=14, d=768)"),
    ("wrist_DINOv3", "Wrist · DINOv3  (g=14, d=768)"),
    ("wrist_SigLIP2", "Wrist · SigLIP2  (g=14, d=768)"),
]
for r_idx, (k_name, row_title) in enumerate(rows_rgb):
    proj = rgb_projs[k_name]
    meta = rgb_summary[k_name]
    for c_idx in range(5):
        ax = fig.add_subplot(gs[r_idx, c_idx + 2])
        plot_eigen_panel(ax, proj[:, :, c_idx])
        if c_idx == 2:
            ax.set_title(
                f"{row_title}   [EffRank={meta['eff_rank']:.1f}]",
                fontsize=10.5, fontweight="bold", pad=6, color="#1e293b"
            )
        if r_idx == 3:
            ax.set_xlabel(f"⟨x − x̄, v_{c_idx+1}⟩", fontsize=10.5, labelpad=5)

fig.savefig(OUT_DIR / "fig1_rgb_vision_svd.png", bbox_inches="tight", dpi=260)
plt.close(fig)
print("Saved fig1_rgb_vision_svd.png")


# --- FIGURE 2: GelSight Tactile (OpenViTac Tactile Encoders vs 2D Vision Encoders!) ---
fig = plt.figure(figsize=(17.2, 11.2), dpi=260, facecolor="white")
gs = gridspec.GridSpec(5, 8, width_ratios=[1.35, 0.12, 1, 1, 1, 1, 1, 1.35], wspace=0.16, hspace=0.36)

fig.suptitle(
    "Observation Scaling Law — Part II: GelSight Visuo-Tactile Subspace  (OpenViTac Tactile Encoders vs. Generic 2D Vision)",
    fontsize=14, fontweight="bold", y=0.975, color="#0f172a"
)

# Left column: Raw GelSight RGB, Enhanced Difference, Ground-Truth Indentation Depth (mm)
ax_raw = fig.add_subplot(gs[0:2, 0])
ax_raw.imshow(tac_cur[target_contact_global_idx])
ax_raw.set_title("GelSight Mini Raw RGB\n(pad_left · 64×64 · t=202)", fontsize=10, fontweight="bold")
ax_raw.axis("off")

diff_vis = np.clip((tac_cur[target_contact_global_idx].astype(np.float32) - tac_bg[target_contact_global_idx].astype(np.float32)) * 3.5 + 128, 0, 255).astype(np.uint8)
ax_dif = fig.add_subplot(gs[2:3, 0])
ax_dif.imshow(diff_vis)
ax_dif.set_title("Tactile Deformation ΔI = I_t − I_0\n(3.5× Contrast Enhanced)", fontsize=9.5, fontweight="bold")
ax_dif.axis("off")

ax_gt = fig.add_subplot(gs[3:5, 0])
gt_mm = tac_depth[target_contact_global_idx] * 1000.0
im_gt = ax_gt.imshow(gt_mm, cmap="magma")
jf_t = forces[target_contact_global_idx]
ax_gt.set_title(
    f"Ground-Truth Indentation (max {gt_mm.max():.2f} mm)\nJaw Force: |F|={np.linalg.norm(jf_t[:3]):.1f} N",
    fontsize=9.5, fontweight="bold", color="#9a3412"
)
ax_gt.axis("off")
plt.colorbar(im_gt, ax=ax_gt, fraction=0.046, pad=0.03, label="mm")

# Center 5 columns: Top-5 SVD Eigenmaps across the 5 encoders
tac_labels = [m[0] for m in tac_models]
for r_idx, label in enumerate(tac_labels):
    proj = tac_projs[label]
    meta = tac_summary[label]
    is_tac = r_idx < 3
    title_color = "#0f766e" if is_tac else "#b91c1c"
    for c_idx in range(5):
        ax = fig.add_subplot(gs[r_idx, c_idx + 2])
        plot_eigen_panel(ax, proj[:, :, c_idx])
        if c_idx == 2:
            ax.set_title(
                f"{label}  (g={meta['grid']}, d={meta['dim']})  "
                f"[Force R²={meta['force_r2']:.2f} | Depth R²={meta['depth_r2']:.2f}]",
                fontsize=10, fontweight="bold", pad=5, color=title_color
            )
        if r_idx == 4:
            ax.set_xlabel(f"⟨x − x̄, v_{c_idx+1}⟩", fontsize=10.5, labelpad=5)

# Right column: Quantitative Probe Bar Chart & Singular Value Decay
ax_bar = fig.add_subplot(gs[0:3, 7])
short_names = ["Sparsh-DINO\n(Tactile)", "Sparsh-MAE\n(Tactile)", "AnyTouch\n(Tactile)", "DINOv3\n(2D Vis)", "SigLIP2\n(2D VLM)"]
y_pos = np.arange(len(tac_labels))
f_r2s = [max(0.0, tac_summary[l]["force_r2"]) for l in tac_labels]
d_r2s = [max(0.0, tac_summary[l]["depth_r2"]) for l in tac_labels]
ax_bar.barh(y_pos - 0.17, d_r2s, height=0.32, color="#0ea5e9", label="3D Indentation R²")
ax_bar.barh(y_pos + 0.17, f_r2s, height=0.32, color="#f97316", label="3D Jaw Force R²")
ax_bar.set_yticks(y_pos)
ax_bar.set_yticklabels(short_names, fontsize=8.5)
ax_bar.invert_yaxis()
ax_bar.set_xlim(0, 1.02)
ax_bar.set_xlabel("Linear Probe R² (Held-out Eps)", fontsize=9)
ax_bar.set_title("Physical Grounding\n(Frozen Linear Probe)", fontsize=10, fontweight="bold")
ax_bar.grid(axis="x", alpha=0.3)
ax_bar.legend(loc="lower right", fontsize=8)

ax_spec = fig.add_subplot(gs[3:5, 7])
colors_spec = ["#0d9488", "#14b8a6", "#0284c7", "#dc2626", "#9333ea"]
for idx_l, label in enumerate(tac_labels):
    sv = np.array(tac_summary[label]["svals"][:32])
    sv = sv / sv[0]
    ls = "-" if idx_l < 3 else "--"
    ax_spec.plot(np.arange(1, len(sv) + 1), sv, linestyle=ls, linewidth=1.8, color=colors_spec[idx_l], label=short_names[idx_l].split("\n")[0])
ax_spec.set_yscale("log")
ax_spec.set_xlabel("Singular Vector Index k", fontsize=9)
ax_spec.set_ylabel("Normalized σ_k / σ_1", fontsize=9)
ax_spec.set_title("Singular Spectrum Decay", fontsize=10, fontweight="bold")
ax_spec.grid(True, alpha=0.3)
ax_spec.legend(fontsize=7.5, loc="upper right")

fig.savefig(OUT_DIR / "fig2_gelsight_tactile_svd.png", bbox_inches="tight", dpi=260)
plt.close(fig)
print("Saved fig2_gelsight_tactile_svd.png")

(OUT_DIR / "summary_rgb_tactile.json").write_text(json.dumps({"rgb": rgb_summary, "tactile": tac_summary}, indent=2))
print("ALL_RGB_TACTILE_DONE")
