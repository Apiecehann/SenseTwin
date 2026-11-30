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
from transformers import ASTModel, WhisperModel

OUT_DIR = (Path(__file__).resolve().parents[1] / "outputs/modality_svd_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)
HUB = (Path(__file__).resolve().parents[1] / "models/huggingface/hub")
ROOT_HUB = Path("/root/.cache/huggingface/hub")
H5_PATH = "/root/gpufree-data/dzh/outputs/lab_cubeplate_16demos/dataset/franka_robotiq_gelsight.h5"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Exact calibrated D455 scene camera parameters from hardware/sensors/presets.py
SCENE_EYE = np.array([0.9203662924871667, 0.38560764287436067, 0.1840949784484737], dtype=np.float32)
SCENE_LOOKAT = np.array([0.06916516866358258, -0.07487602936313204, -0.06772129267819746], dtype=np.float32)
SCENE_UP = np.array([-0.2515042965244012, -0.0632387073744971, 0.9657879967774341], dtype=np.float32)
SCENE_HFOV_DEG = 55.50194183696938


# ---------------- 1. Vectorized GPU FPS, KNN & 3-NN Interpolation ----------------

def gpu_fps_and_knn(xyz: torch.Tensor, num_groups: int = 64, group_size: int = 32):
    """
    xyz: (B, N, 3) float32
    Returns centers: (B, G, 3), neighborhood_idx: (B, G, K)
    """
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, num_groups, dtype=torch.long, device=xyz.device)
    distance = torch.full((B, N), 1e10, dtype=torch.float32, device=xyz.device)
    farthest = torch.zeros(B, dtype=torch.long, device=xyz.device)
    batch_indices = torch.arange(B, dtype=torch.long, device=xyz.device)
    for i in range(num_groups):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)  # (B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=-1)[1]
    centers = torch.gather(xyz, 1, centroids.unsqueeze(-1).expand(-1, -1, 3))  # (B, G, 3)
    dist_mat = torch.cdist(centers, xyz)  # (B, G, N)
    _, knn_idx = torch.topk(dist_mat, k=group_size, dim=-1, largest=False)  # (B, G, K)
    return centers, knn_idx


def interpolate_to_points(xyz: torch.Tensor, centers: torch.Tensor, group_feats: torch.Tensor) -> torch.Tensor:
    """3-NN inverse-distance feature propagation from (B, G, D) -> (B, N, D)."""
    dist = torch.cdist(xyz, centers)  # (B, N, G)
    d3, idx3 = torch.topk(dist, k=3, dim=-1, largest=False)  # (B, N, 3)
    w = 1.0 / (d3 ** 2 + 1e-8)
    w = w / w.sum(dim=-1, keepdim=True)  # (B, N, 3)
    B, N, _ = idx3.shape
    D = group_feats.shape[-1]
    gathered = torch.gather(
        group_feats.unsqueeze(1).expand(-1, N, -1, -1),
        2,
        idx3.unsqueeze(-1).expand(-1, -1, -1, D),
    )  # (B, N, 3, D)
    return (gathered * w.unsqueeze(-1)).sum(dim=2)


# ---------------- 2. Exact Frozen Point-MAE & Uni3D-S Models ----------------

class PointMAEEncoder(nn.Module):
    """Exact match to torch-pointcloud/point-mae-base.pretrain.yatian-pang."""
    def __init__(self, sf_path: Path):
        super().__init__()
        sd = load_file(str(sf_path))
        self.sd = {k.replace("MAE_encoder.", ""): v.to(DEVICE) for k, v in sd.items() if k.startswith("MAE_encoder.")}

    @torch.no_grad()
    def forward_points(self, xyz_raw: torch.Tensor) -> torch.Tensor:
        # Unit-sphere normalize per frame
        c_mean = xyz_raw.mean(dim=1, keepdim=True)
        xyz = xyz_raw - c_mean
        scale = torch.linalg.norm(xyz, dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp(min=1e-6)
        xyz = xyz / scale

        B, N, _ = xyz.shape
        G, K = 64, 32
        centers, knn_idx = gpu_fps_and_knn(xyz, G, K)
        idx_flat = knn_idx.reshape(B, G * K, 1).expand(-1, -1, 3)
        neigh = torch.gather(xyz, 1, idx_flat).reshape(B, G, K, 3) - centers.unsqueeze(2)  # (B, G, K, 3)

        s = self.sd
        # local_mlp: Linear(3->128) -> BN1d(128) -> ReLU -> Linear(128->256)
        x = F.linear(neigh, s["encoder.local_mlp.lins.0.weight"], s["encoder.local_mlp.lins.0.bias"])
        x = F.batch_norm(
            x.reshape(-1, 128),
            s["encoder.local_mlp.norms.0.module.running_mean"],
            s["encoder.local_mlp.norms.0.module.running_var"],
            s["encoder.local_mlp.norms.0.module.weight"],
            s["encoder.local_mlp.norms.0.module.bias"],
            training=False,
        ).reshape(B, G, K, 128)
        x = F.relu(x)
        x = F.linear(x, s["encoder.local_mlp.lins.1.weight"], s["encoder.local_mlp.lins.1.bias"])  # (B, G, K, 256)
        x_max = x.amax(dim=2, keepdim=True).expand(-1, -1, K, -1)
        x = torch.cat([x_max, x], dim=-1)  # (B, G, K, 512)

        # global_mlp: Linear(512->512) -> BN1d(512) -> ReLU -> Linear(512->384)
        x = F.linear(x, s["encoder.global_mlp.lins.0.weight"], s["encoder.global_mlp.lins.0.bias"])
        x = F.batch_norm(
            x.reshape(-1, 512),
            s["encoder.global_mlp.norms.0.module.running_mean"],
            s["encoder.global_mlp.norms.0.module.running_var"],
            s["encoder.global_mlp.norms.0.module.weight"],
            s["encoder.global_mlp.norms.0.module.bias"],
            training=False,
        ).reshape(B, G, K, 512)
        x = F.relu(x)
        x = F.linear(x, s["encoder.global_mlp.lins.1.weight"], s["encoder.global_mlp.lins.1.bias"])  # (B, G, K, 384)
        tok = x.amax(dim=2)  # (B, G, 384)

        # pos_embed: Linear(3->128) -> GELU -> Linear(128->384)
        pe = F.gelu(F.linear(centers, s["pos_embed.lins.0.weight"], s["pos_embed.lins.0.bias"]))
        pe = F.linear(pe, s["pos_embed.lins.1.weight"], s["pos_embed.lins.1.bias"])

        h = tok
        for i in range(12):
            p = f"blocks.blocks.{i}."
            h_in = h + pe
            n1 = F.layer_norm(h_in, (384,), s[p + "norm1.weight"], s[p + "norm1.bias"])
            qkv = F.linear(n1, s[p + "attn.qkv.weight"], s.get(p + "attn.qkv.bias"))
            q, k, v = qkv.reshape(B, G, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind(0)
            attn = F.scaled_dot_product_attention(q, k, v)  # (B, 6, G, 64)
            attn_out = F.linear(attn.transpose(1, 2).reshape(B, G, 384), s[p + "attn.proj.weight"], s[p + "attn.proj.bias"])
            h = h + attn_out
            n2 = F.layer_norm(h, (384,), s[p + "norm2.weight"], s[p + "norm2.bias"])
            m = F.gelu(F.linear(n2, s[p + "mlp.lins.0.weight"], s[p + "mlp.lins.0.bias"]))
            m = F.linear(m, s[p + "mlp.lins.1.weight"], s[p + "mlp.lins.1.bias"])
            h = h + m

        h = F.layer_norm(h, (384,), s["norm.weight"], s["norm.bias"])
        return interpolate_to_points(xyz, centers, h)  # (B, N, 384)


class Uni3DEncoder(nn.Module):
    """Exact match to BAAI/Uni3D uni3d-s (6-ch XYZ+RGB -> EVA-02 ViT -> 1024-D CLIP-aligned space)."""
    def __init__(self, pt_path: Path):
        super().__init__()
        raw = torch.load(str(pt_path), map_location="cpu", weights_only=False)["module"]
        self.sd = {k: v.to(DEVICE, dtype=torch.float32) for k, v in raw.items() if k.startswith("point_encoder.")}

    @torch.no_grad()
    def forward_points(self, xyz_raw: torch.Tensor, rgb_01: torch.Tensor) -> torch.Tensor:
        c_mean = xyz_raw.mean(dim=1, keepdim=True)
        xyz = xyz_raw - c_mean
        scale = torch.linalg.norm(xyz, dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp(min=1e-6)
        xyz = xyz / scale

        B, N, _ = xyz.shape
        G, K = 64, 32
        centers, knn_idx = gpu_fps_and_knn(xyz, G, K)
        idx_xyz = knn_idx.reshape(B, G * K, 1).expand(-1, -1, 3)
        rel_xyz = torch.gather(xyz, 1, idx_xyz).reshape(B, G, K, 3) - centers.unsqueeze(2)
        grp_rgb = torch.gather(rgb_01, 1, idx_xyz).reshape(B, G, K, 3)
        feat6 = torch.cat([rel_xyz, grp_rgb], dim=-1).permute(0, 1, 3, 2).reshape(B * G, 6, K)

        s = self.sd
        # first_conv
        x = F.conv1d(feat6, s["point_encoder.encoder.first_conv.0.weight"], s["point_encoder.encoder.first_conv.0.bias"])
        x = F.batch_norm(
            x,
            s["point_encoder.encoder.first_conv.1.running_mean"],
            s["point_encoder.encoder.first_conv.1.running_var"],
            s["point_encoder.encoder.first_conv.1.weight"],
            s["point_encoder.encoder.first_conv.1.bias"],
            training=False,
        )
        x = F.relu(x)
        x = F.conv1d(x, s["point_encoder.encoder.first_conv.3.weight"], s["point_encoder.encoder.first_conv.3.bias"])
        fg = x.amax(dim=2, keepdim=True)
        x = torch.cat([fg.expand(-1, -1, K), x], dim=1)  # (B*G, 512, K)
        # second_conv
        x = F.conv1d(x, s["point_encoder.encoder.second_conv.0.weight"], s["point_encoder.encoder.second_conv.0.bias"])
        x = F.batch_norm(
            x,
            s["point_encoder.encoder.second_conv.1.running_mean"],
            s["point_encoder.encoder.second_conv.1.running_var"],
            s["point_encoder.encoder.second_conv.1.weight"],
            s["point_encoder.encoder.second_conv.1.bias"],
            training=False,
        )
        x = F.relu(x)
        x = F.conv1d(x, s["point_encoder.encoder.second_conv.3.weight"], s["point_encoder.encoder.second_conv.3.bias"])
        tok512 = x.amax(dim=2).reshape(B, G, 512)
        tok = F.linear(tok512, s["point_encoder.encoder2trans.weight"], s["point_encoder.encoder2trans.bias"])  # (B, G, 384)

        pe = F.gelu(F.linear(centers, s["point_encoder.pos_embed.0.weight"], s["point_encoder.pos_embed.0.bias"]))
        pe = F.linear(pe, s["point_encoder.pos_embed.2.weight"], s["point_encoder.pos_embed.2.bias"])

        cls_tok = s["point_encoder.cls_token"].expand(B, -1, -1)
        cls_pos = s["point_encoder.cls_pos"].expand(B, -1, -1)
        h = torch.cat([cls_tok, tok], dim=1) + torch.cat([cls_pos, pe], dim=1)  # (B, 65, 384)

        for i in range(12):
            p = f"point_encoder.visual.blocks.{i}."
            n1 = F.layer_norm(h, (384,), s[p + "norm1.weight"], s[p + "norm1.bias"])
            qkv_b = torch.cat([s[p + "attn.q_bias"], torch.zeros_like(s[p + "attn.q_bias"]), s[p + "attn.v_bias"]], dim=0)
            qkv = F.linear(n1, s[p + "attn.qkv.weight"], qkv_b)
            q, k, v = qkv.reshape(B, 65, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind(0)
            attn = F.scaled_dot_product_attention(q, k, v)
            h = h + F.linear(attn.transpose(1, 2).reshape(B, 65, 384), s[p + "attn.proj.weight"], s[p + "attn.proj.bias"])
            n2 = F.layer_norm(h, (384,), s[p + "norm2.weight"], s[p + "norm2.bias"])
            fc1 = F.linear(n2, s[p + "mlp.fc1.weight"], s[p + "mlp.fc1.bias"])
            x1, x2 = fc1.chunk(2, dim=-1)
            m = F.linear(F.silu(x1) * x2, s[p + "mlp.fc2.weight"], s[p + "mlp.fc2.bias"])
            h = h + m

        h = F.layer_norm(h[:, 1:, :], (384,), s["point_encoder.visual.fc_norm.weight"], s["point_encoder.visual.fc_norm.bias"])
        h1024 = F.linear(h, s["point_encoder.trans2embed.weight"], s["point_encoder.trans2embed.bias"])  # (B, 64, 1024)
        return interpolate_to_points(xyz, centers, h1024)  # (B, N, 1024)


class TimmViTGrid(nn.Module):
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

    @torch.no_grad()
    def forward_grid(self, rgb_01: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        mean = self.mean.to(rgb_01.device, rgb_01.dtype)
        std = self.std.to(rgb_01.device, rgb_01.dtype)
        x = (rgb_01 - mean) / std
        feats = self.model.forward_features(x)
        spatial = feats[:, self.num_prefix :, :]
        return spatial.reshape(rgb_01.shape[0], gh, gw, -1)


def project_world_to_scene_uv(xyz_w: np.ndarray) -> np.ndarray:
    """Exact pinhole projection of world XYZ (..., 3) to normalized grid coords (..., 2) in [-1, 1] for scene D455."""
    fwd = SCENE_LOOKAT - SCENE_EYE
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, SCENE_UP)
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)

    d = xyz_w - SCENE_EYE
    zc = np.clip(d @ fwd, 0.05, None)
    xc = d @ right
    yc = d @ up
    tan_h = math.tan(math.radians(SCENE_HFOV_DEG * 0.5))
    tan_v = (120.0 / 160.0) * tan_h  # 4:3 sensor aspect
    u_norm = np.clip(xc / (zc * tan_h), -1.0, 1.0)
    v_norm = np.clip(-yc / (zc * tan_v), -1.0, 1.0)
    return np.stack([u_norm, v_norm], axis=-1).astype(np.float32)


# ---------------- 3. Load Data for 3D PointCloud & Audio ----------------

print("Loading 3D PointClouds, Scene RGB, Audio Mel, and Forces across 14 episodes...")
pc_list, sc_list = [], []
aud_ep_mels = []
aud_ep_forces = []
target_ep = 4
target_t = 202
target_pc_idx = None
pc_cursor = 0

with h5py.File(H5_PATH, "r") as f:
    for ep_i in range(14):
        ep = f[f"episode_{ep_i:04d}"]
        T = ep["action"].shape[0]
        pc = ep["observation.sensors/pointcloud_fused:workspace/values"][:]  # (T, 512, 6)
        sc = ep["observation.images.scene"][:]                              # (T, 120, 160, 3)
        aud = ep["observation.sensors/audio:mic/values"][:, :, -1, 0]        # (T, 64) causal Mel strip
        jf = ep["observation.sensors/force:jaw_6d/values"][:]                # (T, 6)

        # Subsample every 4 frames for 3D point cloud SVD (~960 frames * 512 pts = 491k 3D tokens!)
        idxs = sorted(set(range(0, T, 4)) | ({target_t} if ep_i == target_ep else set()))
        for t in idxs:
            if ep_i == target_ep and t == target_t:
                target_pc_idx = pc_cursor
            pc_list.append(pc[t])
            sc_list.append(sc[t])
            pc_cursor += 1

        # Standardize episode length to first 256 frames for aligned (64_freq, 256_time) full-episode Mel spectrogram
        L_use = 256
        mel_ft = aud[:L_use].T  # (64_freq, 256_time)
        f_mag = np.linalg.norm(jf[:L_use, :3], axis=1)
        aud_ep_mels.append(mel_ft)
        aud_ep_forces.append(f_mag)

pc_arr = np.stack(pc_list, axis=0)            # (N_pc, 512, 6)
sc_arr = np.stack(sc_list, axis=0)            # (N_pc, 120, 160, 3)
aud_mels = np.stack(aud_ep_mels, axis=0)      # (14, 64, 256)
aud_forces = np.stack(aud_ep_forces, axis=0)  # (14, 256)
print(f"Loaded N_pc={len(pc_arr)} frames (target_pc_idx={target_pc_idx}), Audio episodes={aud_mels.shape}")


# ---------------- 4. Run 3D PointCloud SVD (Native 3D vs 2D-Lifted) ----------------

print("Loading Point-MAE, Uni3D-S, DINOv3, SigLIP2...")
pmae = PointMAEEncoder(next((HUB / "models--torch-pointcloud--point-mae-base.pretrain.yatian-pang").rglob("*.safetensors")))
uni3d = Uni3DEncoder(next((HUB / "models--BAAI--Uni3D").rglob("model.pt")))
dinov3 = TimmViTGrid("vit_base_patch16_dinov3.lvd1689m", str(HUB)).to(DEVICE).eval()
siglip2 = TimmViTGrid("vit_base_patch16_siglip_224.v2_webli", str(HUB)).to(DEVICE).eval()


@torch.no_grad()
def extract_native_3d(kind: str, bs: int = 64) -> np.ndarray:
    outs = []
    for i in range(0, len(pc_arr), bs):
        b = torch.from_numpy(pc_arr[i : i + bs]).to(DEVICE, dtype=torch.float32)
        if kind == "pmae":
            f3d = pmae.forward_points(b[:, :, :3])
        else:
            f3d = uni3d.forward_points(b[:, :, :3], b[:, :, 3:])
        outs.append(f3d.cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def extract_lifted_2d(vit_model: TimmViTGrid, bs: int = 64) -> np.ndarray:
    uv = project_world_to_scene_uv(pc_arr[:, :, :3])  # (N_pc, 512, 2)
    outs = []
    for i in range(0, len(pc_arr), bs):
        imgs = torch.from_numpy(sc_arr[i : i + bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
        imgs = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            grid2d = vit_model.forward_grid(imgs, 14, 14).float()  # (B, 14, 14, D)
        feat_chw = grid2d.permute(0, 3, 1, 2)  # (B, D, 14, 14)
        uv_b = torch.from_numpy(uv[i : i + bs]).to(DEVICE, dtype=torch.float32).unsqueeze(2)  # (B, 512, 1, 2)
        sampled = F.grid_sample(feat_chw, uv_b, mode="bilinear", padding_mode="border", align_corners=False)  # (B, D, 512, 1)
        outs.append(sampled.squeeze(-1).permute(0, 2, 1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def svd_pointcloud_metrics(pt_feats: np.ndarray, xyz_all: np.ndarray):
    # pt_feats: (M, 512, D), xyz_all: (M, 512, 3)
    M, P, D = pt_feats.shape
    X = torch.from_numpy(pt_feats.reshape(-1, D)).to(DEVICE, dtype=torch.float32)
    mean_v = X.mean(dim=0, keepdim=True)
    Xc = X - mean_v
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    eigvals = torch.clamp(eigvals.flip(0), min=1e-12)
    V = eigvecs.flip(1).to(torch.float32)
    svals = torch.sqrt(eigvals).cpu().numpy()
    p = svals / (svals.sum() + 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))

    # Held-out episode linear probe to true 3D Euclidean XYZ (tests metric 3D fidelity vs projective ray bleeding!)
    Xp = torch.cat([Xc @ V[:, :64], torch.ones(Xc.shape[0], 1, device=DEVICE)], dim=1)
    Y = torch.from_numpy(xyz_all.reshape(-1, 3)).to(DEVICE, dtype=torch.float32)
    split = int(0.78 * Xp.shape[0])
    X_tr, X_te = Xp[:split], Xp[split:]
    Y_tr, Y_te = Y[:split], Y[split:]
    reg = 10.0 * torch.eye(Xp.shape[1], device=DEVICE)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
    pred = X_te @ W
    ss_res = ((Y_te - pred) ** 2).sum(dim=0)
    ss_tot = ((Y_te - Y_te.mean(dim=0, keepdim=True)) ** 2).sum(dim=0) + 1e-8
    xyz_r2 = float(torch.clamp(1.0 - ss_res.sum() / ss_tot.sum(), -1.0, 1.0).item())
    depth_z_r2 = float(torch.clamp(1.0 - ss_res[2] / ss_tot[2], -1.0, 1.0).item())

    # Project target frame (512, 5)
    t_c = torch.from_numpy(pt_feats[target_pc_idx]).to(DEVICE) - mean_v
    proj5 = (t_c @ V[:, :5]).cpu().numpy()
    # Consistent sign: higher Z points positive if correlated
    z_t = xyz_all[target_pc_idx, :, 2]
    for k in range(5):
        if np.corrcoef(proj5[:, k], z_t)[0, 1] < 0:
            proj5[:, k] *= -1.0
    return {
        "dim": D,
        "eff_rank": eff_rank,
        "xyz_r2": xyz_r2,
        "z_r2": depth_z_r2,
        "svals": svals[:64].tolist(),
        "proj5": proj5,
    }


pc_models = [
    ("Point-MAE (Native 3D SSL)", lambda: extract_native_3d("pmae")),
    ("Uni3D-S (Native 3D XYZ+RGB)", lambda: extract_native_3d("uni3d")),
    ("2D-Lifted DINOv3 (Ray Backproj)", lambda: extract_lifted_2d(dinov3)),
    ("2D-Lifted SigLIP2 (Ray Backproj)", lambda: extract_lifted_2d(siglip2)),
]

pc_summary = {}
for name, fn in pc_models:
    feats = fn()
    res = svd_pointcloud_metrics(feats, pc_arr[:, :, :3])
    pc_summary[name] = res
    print(f"  [3D PC · {name}] d={res['dim']} | EffRank={res['eff_rank']:.1f} | 3D_XYZ_R2={res['xyz_r2']:.3f} | Height_Z_R2={res['z_r2']:.3f}")


# --- Plot FIGURE 3: 3D PointCloud Native 3D vs 2D-Lifted ---
fig = plt.figure(figsize=(17.6, 9.8), dpi=260, facecolor="white")
gs = gridspec.GridSpec(4, 8, width_ratios=[1.35, 0.10, 1, 1, 1, 1, 1, 1.55], wspace=0.18, hspace=0.34)

fig.suptitle(
    "Observation Scaling Law — Part III: 3D PointCloud Subspace  (Native 3D Pretrained Encoders vs. 2D-Lifted Vision Features)",
    fontsize=14, fontweight="bold", y=0.975, color="#0f172a"
)

target_xyz = pc_arr[target_pc_idx, :, :3]
target_rgb = np.clip(pc_arr[target_pc_idx, :, 3:], 0.0, 1.0)

def style_3d_ax(ax, x, y, z, c_vals, cmap=None, vmin=None, vmax=None):
    if cmap is None:
        ax.scatter(x, y, z, c=c_vals, s=11, alpha=0.92, edgecolors="none")
    else:
        ax.scatter(x, y, z, c=c_vals, cmap=cmap, vmin=vmin, vmax=vmax, s=11, alpha=0.92, edgecolors="none")
    ax.view_init(elev=26, azim=-48)
    ax.set_xlim(x.min() - 0.03, x.max() + 0.03)
    ax.set_ylim(y.min() - 0.03, y.max() + 0.03)
    ax.set_zlim(z.min() - 0.02, z.max() + 0.04)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(False)

ax_in_img = fig.add_subplot(gs[0:2, 0])
ax_in_img.imshow(sc_arr[target_pc_idx])
ax_in_img.set_title("Calibrated Scene View (D455)\nEpisode 04 · Frame t=202", fontsize=10, fontweight="bold")
ax_in_img.axis("off")

ax_in_pc = fig.add_subplot(gs[2:4, 0], projection="3d")
style_3d_ax(ax_in_pc, target_xyz[:, 0], target_xyz[:, 1], target_xyz[:, 2], target_rgb)
ax_in_pc.set_title("Fused Workspace PointCloud\n(N=512 · True XYZ+RGB)", fontsize=10, fontweight="bold")

pc_names = [m[0] for m in pc_models]
for r_idx, name in enumerate(pc_names):
    res = pc_summary[name]
    proj5 = res["proj5"]
    t_col = "#0f766e" if r_idx < 2 else "#b91c1c"
    for c_idx in range(5):
        ax = fig.add_subplot(gs[r_idx, c_idx + 2], projection="3d")
        vals = proj5[:, c_idx]
        vm = np.percentile(np.abs(vals), 96) + 1e-6
        style_3d_ax(ax, target_xyz[:, 0], target_xyz[:, 1], target_xyz[:, 2], vals, cmap="RdBu_r", vmin=-vm, vmax=vm)
        if c_idx == 2:
            ax.set_title(
                f"{name}  (d={res['dim']})  [3D XYZ R²={res['xyz_r2']:.2f} | Z-Height R²={res['z_r2']:.2f}]",
                fontsize=10, fontweight="bold", pad=2, color=t_col
            )
        if r_idx == 3:
            ax.text2D(0.5, -0.06, f"⟨x_p − x̄, v_{c_idx+1}⟩", transform=ax.transAxes, ha="center", fontsize=10)

# Right bar chart (inset left padding via sub-axes margin)
gs_right = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 7], hspace=0.38)
ax_b3 = fig.add_subplot(gs_right[0])
# shift right subplot slightly right via position tweak after tight layout or clean short labels
short_pc = ["Point-MAE\n(3D SSL)", "Uni3D-S\n(3D+RGB)", "2D-Lifted\nDINOv3", "2D-Lifted\nSigLIP2"]
yp = np.arange(len(pc_names))
ax_b3.barh(yp - 0.17, [pc_summary[n]["xyz_r2"] for n in pc_names], height=0.32, color="#0ea5e9", label="3D XYZ Metric R²")
ax_b3.barh(yp + 0.17, [pc_summary[n]["z_r2"] for n in pc_names], height=0.32, color="#10b981", label="Z-Height R²")
ax_b3.set_yticks(yp)
ax_b3.set_yticklabels(short_pc, fontsize=8.5)
ax_b3.invert_yaxis()
ax_b3.set_xlim(0, 1.04)
ax_b3.set_xlabel("Held-out 3D Metric Probe R²", fontsize=9)
ax_b3.set_title("Euclidean 3D Fidelity\n(Native 3D vs. Ray-Lifted 2D)", fontsize=10, fontweight="bold")
ax_b3.grid(axis="x", alpha=0.3)
ax_b3.legend(loc="lower right", fontsize=8)

ax_s3 = fig.add_subplot(gs_right[1])
c3 = ["#0d9488", "#0284c7", "#dc2626", "#9333ea"]
for idx_l, n in enumerate(pc_names):
    sv = np.array(pc_summary[n]["svals"][:32])
    sv = sv / sv[0]
    ax_s3.plot(np.arange(1, len(sv) + 1), sv, "-" if idx_l < 2 else "--", lw=1.8, color=c3[idx_l], label=short_pc[idx_l].replace("\n", " "))
ax_s3.set_yscale("log")
ax_s3.set_xlabel("Singular Vector Index k", fontsize=9)
ax_s3.set_ylabel("Normalized σ_k / σ_1", fontsize=9)
ax_s3.set_title("3D Token Singular Spectrum", fontsize=10, fontweight="bold")
ax_s3.grid(True, alpha=0.3)
ax_s3.legend(fontsize=7.5, loc="upper right")

# Add small horizontal gap before right column
for ax_r in (ax_b3, ax_s3):
    pos = ax_r.get_position()
    ax_r.set_position([pos.x0 + 0.035, pos.y0, pos.width - 0.02, pos.height])

fig.savefig(OUT_DIR / "fig3_pointcloud_3d_vs_2d_svd.png", bbox_inches="tight", dpi=260)
plt.close(fig)
print("Saved fig3_pointcloud_3d_vs_2d_svd.png")


# ---------------- 5. Run Contact Audio SVD (AST vs Whisper vs 2D Vision) ----------------

print("Loading AST (AudioSet ViT) and Whisper-Base Encoder...")
ast_snap = next((ROOT_HUB / "models--MIT--ast-finetuned-audioset-10-10-0.4593" / "snapshots").iterdir())
ast_model = ASTModel.from_pretrained(str(ast_snap)).to(DEVICE).eval()
whisper_snap = next((HUB / "models--openai--whisper-base" / "snapshots").iterdir())
whisper_enc = WhisperModel.from_pretrained(str(whisper_snap)).encoder.to(DEVICE).eval()


@torch.no_grad()
def extract_audio_ast(mels_14: np.ndarray) -> np.ndarray:
    # mels_14: (14, 64_freq, 256_time) in [-8, 0] -> standardize & resize to (14, 1024_time, 128_freq)
    x = torch.from_numpy(mels_14).unsqueeze(1).to(DEVICE, dtype=torch.float32)  # (14, 1, 64, 256)
    x = (x - x.mean()) / (x.std() + 1e-6)
    x_tf = F.interpolate(x, size=(128, 1024), mode="bilinear", align_corners=False).squeeze(1).transpose(1, 2)  # (14, 1024_t, 128_f)
    out = ast_model(input_values=x_tf).last_hidden_state[:, 2:, :]  # (14, 1212, 768) -> (14, 12_freq, 101_time, 768)
    return out.reshape(14, 12, 101, 768).cpu().numpy()


@torch.no_grad()
def extract_audio_whisper(mels_14: np.ndarray) -> np.ndarray:
    # Whisper expects (B, 80_freq, 3000_time); place our episode in first 512 frames -> 256 output time tokens!
    x = torch.from_numpy(mels_14).unsqueeze(1).to(DEVICE, dtype=torch.float32)
    x = (x - x.mean()) / (x.std() + 1e-6)
    x80 = F.interpolate(x, size=(80, 512), mode="bilinear", align_corners=False).squeeze(1)  # (14, 80, 512)
    pad = torch.zeros(14, 80, 3000, device=DEVICE, dtype=torch.float32)
    pad[:, :, :512] = x80
    out = whisper_enc(pad).last_hidden_state[:, :256, :]  # (14, 256_time, 512)
    # Tile across 12 virtual display rows so 1D time strip aligns visually with 2D time-freq heatmaps
    return np.repeat(out.unsqueeze(1).cpu().numpy(), 12, axis=1)  # (14, 12, 256, 512)


@torch.no_grad()
def extract_audio_2d_vit(vit_model: TimmViTGrid, mels_14: np.ndarray) -> np.ndarray:
    # Convert 2D spectrogram (64_freq, 256_time) to 3-ch [0, 1] image (224_freq, 448_time -> 14x28 patches)
    x = torch.from_numpy(mels_14).unsqueeze(1).to(DEVICE, dtype=torch.float32)
    xmin, xmax = x.amin(dim=(2, 3), keepdim=True), x.amax(dim=(2, 3), keepdim=True)
    x01 = ((x - xmin) / (xmax - xmin + 1e-6)).repeat(1, 3, 1, 1)
    x01 = F.interpolate(x01, size=(224, 448), mode="bilinear", align_corners=False)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sp = vit_model.forward_grid(x01, 14, 28).float()  # (14, 14_freq, 28_time, 768)
    return sp.cpu().numpy()


def svd_audio_metrics(toks_4d: np.ndarray, mels_14: np.ndarray, forces_14: np.ndarray):
    # toks_4d: (14, Fg, Tg, D)
    E, Fg, Tg, D = toks_4d.shape
    X = torch.from_numpy(toks_4d.reshape(-1, D)).to(DEVICE, dtype=torch.float32)
    mean_v = X.mean(dim=0, keepdim=True)
    Xc = X - mean_v
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    eigvals = torch.clamp(eigvals.flip(0), min=1e-12)
    V = eigvecs.flip(1).to(torch.float32)
    svals = torch.sqrt(eigvals).cpu().numpy()
    p = svals / (svals.sum() + 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))

    # Temporal Acoustic Energy / Contact Transient R²: pool over freq -> interpolate to 256 steps -> predict Mel acoustic energy envelope & |dF/dt|
    tf_c = torch.from_numpy(toks_4d).to(DEVICE, dtype=torch.float32) - mean_v.view(1, 1, 1, D)
    t_pool = tf_c.mean(dim=1) @ V[:, :24]  # (14, Tg, 24)
    t_256 = F.interpolate(t_pool.permute(0, 2, 1), size=256, mode="linear", align_corners=False).permute(0, 2, 1)  # (14, 256, 24)
    Z = torch.cat([t_256.reshape(-1, 24), torch.ones(14 * 256, 1, device=DEVICE)], dim=1)

    # Acoustic high-freq transient energy (top half of Mel bins 32..64)
    hf_energy = torch.from_numpy(mels_14[:, 32:, :].mean(axis=1).reshape(-1, 1)).to(DEVICE, dtype=torch.float32)
    split = 11 * 256
    reg = 5.0 * torch.eye(Z.shape[1], device=DEVICE)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(Z[:split].T @ Z[:split] + reg, Z[:split].T @ hf_energy[:split])
    pred = Z[split:] @ W
    ss_res = ((hf_energy[split:] - pred) ** 2).sum()
    ss_tot = ((hf_energy[split:] - hf_energy[split:].mean()) ** 2).sum() + 1e-8
    hf_r2 = float(torch.clamp(1.0 - ss_res / ss_tot, -1.0, 1.0).item())

    proj_ep = (tf_c[target_ep] @ V[:, :5]).cpu().numpy()  # (Fg, Tg, 5)
    return {
        "grid_shape": [Fg, Tg],
        "dim": D,
        "eff_rank": eff_rank,
        "hf_transient_r2": hf_r2,
        "svals": svals[:64].tolist(),
        "proj5": proj_ep,
    }


aud_models = [
    ("AST (AudioSet Acoustic ViT)", lambda: extract_audio_ast(aud_mels)),
    ("Whisper-Base (Speech 1D Enc)", lambda: extract_audio_whisper(aud_mels)),
    ("DINOv3 (2D Vision on Mel)", lambda: extract_audio_2d_vit(dinov3, aud_mels)),
    ("SigLIP2 (2D VLM on Mel)", lambda: extract_audio_2d_vit(siglip2, aud_mels)),
]

aud_summary = {}
for name, fn in aud_models:
    toks = fn()
    res = svd_audio_metrics(toks, aud_mels, aud_forces)
    aud_summary[name] = res
    print(f"  [Audio · {name}] grid={res['grid_shape']} d={res['dim']} | EffRank={res['eff_rank']:.1f} | HighFreq_Impact_R2={res['hf_transient_r2']:.3f}")


# --- Plot FIGURE 4: Contact Audio SVD (Freq x Time Eigenmaps) ---
fig = plt.figure(figsize=(17.6, 9.2), dpi=260, facecolor="white")
gs = gridspec.GridSpec(4, 8, width_ratios=[1.55, 0.10, 1, 1, 1, 1, 1, 1.50], wspace=0.16, hspace=0.38)

fig.suptitle(
    "Observation Scaling Law — Part IV: Contact Audio Spectrogram Subspace  (Acoustic AST vs. Speech Whisper vs. 2D Vision)",
    fontsize=14, fontweight="bold", y=0.975, color="#0f172a"
)

ax_mel = fig.add_subplot(gs[0:2, 0])
ax_mel.imshow(aud_mels[target_ep], origin="lower", aspect="auto", cmap="magma")
ax_mel.set_title("Input Causal Log-Mel (64×256)\nEpisode 04 · Full Grasp-to-Place", fontsize=10, fontweight="bold")
ax_mel.set_ylabel("Mel Freq Bin", fontsize=9)
ax_mel.set_xticks([0, 128, 224])
ax_mel.set_xticklabels(["0s", "4.3s", "7.5s (Impact)"], fontsize=8)

ax_frc = fig.add_subplot(gs[2:4, 0])
t_sec = np.arange(256) / 30.0
ax_frc.plot(t_sec, aud_forces[target_ep], color="#ea580c", lw=1.8, label="|F_jaw| [N]")
ax_frc_tw = ax_frc.twinx()
ax_frc_tw.plot(t_sec, aud_mels[target_ep, 32:, :].mean(axis=0), color="#2563eb", lw=1.3, alpha=0.85, label="HF Mel Energy")
ax_frc.set_title("Synchronized Contact Force &\nHigh-Freq Acoustic Transient", fontsize=9.5, fontweight="bold")
ax_frc.set_xlabel("Episode Time [s]", fontsize=9)
ax_frc.set_ylabel("Jaw Force [N]", color="#ea580c", fontsize=8.5)
ax_frc_tw.set_ylabel("HF Log-Mel", color="#2563eb", fontsize=8.5)
ax_frc.grid(True, alpha=0.25)

aud_names = [m[0] for m in aud_models]
for r_idx, name in enumerate(aud_names):
    res = aud_summary[name]
    proj5 = res["proj5"]
    t_col = "#0f766e" if r_idx == 0 else ("#b45309" if r_idx == 1 else "#b91c1c")
    for c_idx in range(5):
        ax = fig.add_subplot(gs[r_idx, c_idx + 2])
        g2 = proj5[:, :, c_idx]
        vm = np.percentile(np.abs(g2), 97) + 1e-6
        ax.imshow(g2, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.8)
        if c_idx == 2:
            ax.set_title(
                f"{name}  ({res['grid_shape'][0]}×{res['grid_shape'][1]}, d={res['dim']})  [HF Impact R²={res['hf_transient_r2']:.2f}]",
                fontsize=10, fontweight="bold", pad=5, color=t_col
            )
        if r_idx == 3:
            ax.set_xlabel(f"⟨x − x̄, v_{c_idx+1}⟩  (Time →)", fontsize=9.5, labelpad=4)

gs_ra = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 7], hspace=0.40)
ax_ba = fig.add_subplot(gs_ra[0])
short_aud = ["AST\n(AudioSet)", "Whisper\n(Speech)", "DINOv3\n(2D Vis)", "SigLIP2\n(2D VLM)"]
ya = np.arange(len(aud_names))
ax_ba.barh(ya, [max(0.0, aud_summary[n]["hf_transient_r2"]) for n in aud_names], height=0.5, color=["#0d9488", "#d97706", "#dc2626", "#9333ea"])
ax_ba.set_yticks(ya)
ax_ba.set_yticklabels(short_aud, fontsize=8.5)
ax_ba.invert_yaxis()
ax_ba.set_xlim(0, 1.04)
ax_ba.set_xlabel("High-Freq Transient Probe R²", fontsize=9)
ax_ba.set_title("Contact Impact Fidelity\n(Held-out Episodes)", fontsize=10, fontweight="bold")
ax_ba.grid(axis="x", alpha=0.3)

ax_sa = fig.add_subplot(gs_ra[1])
ca = ["#0d9488", "#d97706", "#dc2626", "#9333ea"]
for idx_l, n in enumerate(aud_names):
    sv = np.array(aud_summary[n]["svals"][:32])
    sv = sv / sv[0]
    ax_sa.plot(np.arange(1, len(sv) + 1), sv, "-" if idx_l == 0 else "--", lw=1.8, color=ca[idx_l], label=short_aud[idx_l].replace("\n", " "))
ax_sa.set_yscale("log")
ax_sa.set_xlabel("Singular Vector Index k", fontsize=9)
ax_sa.set_ylabel("Normalized σ_k / σ_1", fontsize=9)
ax_sa.set_title("Spectrogram Singular Spectrum", fontsize=10, fontweight="bold")
ax_sa.grid(True, alpha=0.3)
ax_sa.legend(fontsize=7.5, loc="upper right")

for ax_r in (ax_ba, ax_sa):
    pos = ax_r.get_position()
    ax_r.set_position([pos.x0 + 0.035, pos.y0, pos.width - 0.02, pos.height])

fig.savefig(OUT_DIR / "fig4_contact_audio_svd.png", bbox_inches="tight", dpi=260)
plt.close(fig)
print("Saved fig4_contact_audio_svd.png")

# Save summary JSON (without large proj5 arrays)
clean_pc = {k: {kk: vv for kk, vv in v.items() if kk != "proj5"} for k, v in pc_summary.items()}
clean_aud = {k: {kk: vv for kk, vv in v.items() if kk != "proj5"} for k, v in aud_summary.items()}
(OUT_DIR / "summary_pc_audio.json").write_text(json.dumps({"pointcloud": clean_pc, "audio": clean_aud}, indent=2))
print("ALL_PC_AUDIO_DONE")
