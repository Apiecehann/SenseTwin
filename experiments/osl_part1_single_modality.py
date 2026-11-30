import argparse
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
from transformers import ASTModel, CLIPVisionConfig, CLIPVisionModel, WhisperModel

HUB = (Path(__file__).resolve().parents[1] / "models/huggingface/hub")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Exact calibrated D455 scene camera parameters from hardware/sensors/presets.py
SCENE_EYE = np.array([0.9203662924871667, 0.38560764287436067, 0.1840949784484737], dtype=np.float32)
SCENE_LOOKAT = np.array([0.06916516866358258, -0.07487602936313204, -0.06772129267819746], dtype=np.float32)
SCENE_UP = np.array([-0.2515042965244012, -0.0632387073744971, 0.9657879967774341], dtype=np.float32)
SCENE_HFOV_DEG = 55.50194183696938


# ===================== 1. Frozen Pretrained Encoder Definitions =====================

class SparshFourierPosEmbed(nn.Module):
    def __init__(self, num_bands: int = 192):
        super().__init__()
        self.register_buffer("frequency_bands", torch.ones(2, num_bands), persistent=True)

    def forward(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        ys = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        fb = self.frequency_bands.float()
        ang_y = math.pi * yy.unsqueeze(-1) * fb[0]
        ang_x = math.pi * xx.unsqueeze(-1) * fb[1]
        pe = torch.cat([torch.sin(ang_y), torch.cos(ang_y), torch.sin(ang_x), torch.cos(ang_x)], dim=-1)
        return pe.reshape(1, h * w, -1).to(dtype=dtype)


class SparshViTBase(nn.Module):
    def __init__(self, has_register: bool = True):
        super().__init__()
        base = timm.create_model("vit_base_patch16_224", pretrained=False, in_chans=6, num_classes=0, init_values=1e-5)
        self.patch_embed = base.patch_embed
        self.pos_embed = SparshFourierPosEmbed(192)
        self.has_register = has_register
        if has_register:
            self.register_tokens = nn.Parameter(torch.zeros(1, 1, 768))
        self.blocks = base.blocks
        self.norm = base.norm

    def forward_spatial(self, x6: torch.Tensor) -> torch.Tensor:
        B = x6.shape[0]
        x = self.patch_embed.proj(x6)
        gh, gw = x.shape[-2], x.shape[-1]
        x = x.flatten(2).transpose(1, 2) + self.pos_embed(gh, gw, x.device, x.dtype)
        if self.has_register:
            x = torch.cat([x, self.register_tokens.expand(B, -1, -1)], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        if self.has_register:
            x = x[:, : gh * gw, :]
        return x.reshape(B, gh, gw, -1)


def load_sparsh(variant: str) -> SparshViTBase:
    sub = "models--facebook--sparsh-dino-base" if variant == "dino" else "models--facebook--sparsh-mae-base"
    sf = next((HUB / sub).rglob("*.safetensors"))
    m = SparshViTBase(has_register=(variant == "dino"))
    m.load_state_dict(load_file(str(sf)), strict=True)
    return m.to(DEVICE).eval()


class AnyTouchViT(nn.Module):
    def __init__(self, ckpt_path: Path):
        super().__init__()
        cfg = CLIPVisionConfig(
            hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
            num_attention_heads=16, image_size=224, patch_size=14, projection_dim=768,
        )
        self.touch_model = CLIPVisionModel(cfg).vision_model
        self.sensor_token = nn.Parameter(torch.zeros(10, 5, 1024))
        self.touch_projection = nn.Linear(1024, 768, bias=False)
        full_sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)["model"]
        tm_sd = {k.replace("touch_mae_model.touch_model.", ""): v for k, v in full_sd.items() if k.startswith("touch_mae_model.touch_model.")}
        self.touch_model.load_state_dict(tm_sd, strict=True)
        self.sensor_token.data.copy_(full_sd["touch_mae_model.sensor_token"])
        self.touch_projection.weight.data.copy_(full_sd["touch_mae_model.touch_projection.weight"])

    def forward_spatial(self, rgb: torch.Tensor, sensor_id: int = 0) -> torch.Tensor:
        B = rgb.shape[0]
        emb = self.touch_model.embeddings(rgb)
        sens = self.sensor_token[sensor_id].unsqueeze(0).expand(B, -1, -1).to(emb.dtype)
        h = torch.cat([emb[:, :1, :], sens, emb[:, 1:, :]], dim=1)
        h = self.touch_model.pre_layrnorm(h)
        h = self.touch_model.encoder(inputs_embeds=h).last_hidden_state
        h = self.touch_model.post_layernorm(h)
        return self.touch_projection(h[:, 6:, :]).reshape(B, 16, 16, 768)


class TimmViTGrid(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        try:
            self.model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True, cache_dir=str(HUB))
        except TypeError:
            self.model = timm.create_model(model_name, pretrained=True, num_classes=0, cache_dir=str(HUB))
        cfg = timm.data.resolve_model_data_config(self.model)
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        self.num_prefix = int(getattr(self.model, "num_prefix_tokens", 0))

    def forward_grid(self, rgb_01: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        mean = self.mean.to(rgb_01.device, rgb_01.dtype)
        std = self.std.to(rgb_01.device, rgb_01.dtype)
        feats = self.model.forward_features((rgb_01 - mean) / std)
        if feats.ndim == 4:
            if feats.shape[1] > feats.shape[-1]:
                feats = feats.permute(0, 2, 3, 1).contiguous()
            return feats
        return feats[:, self.num_prefix :, :].reshape(rgb_01.shape[0], gh, gw, -1)


def gpu_fps_and_knn(xyz: torch.Tensor, num_groups: int = 64, group_size: int = 32):
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, num_groups, dtype=torch.long, device=xyz.device)
    distance = torch.full((B, N), 1e10, dtype=torch.float32, device=xyz.device)
    farthest = torch.zeros(B, dtype=torch.long, device=xyz.device)
    batch_indices = torch.arange(B, dtype=torch.long, device=xyz.device)
    for i in range(num_groups):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=-1)[1]
    centers = torch.gather(xyz, 1, centroids.unsqueeze(-1).expand(-1, -1, 3))
    _, knn_idx = torch.topk(torch.cdist(centers, xyz), k=group_size, dim=-1, largest=False)
    return centers, knn_idx


def interpolate_to_points(xyz: torch.Tensor, centers: torch.Tensor, group_feats: torch.Tensor) -> torch.Tensor:
    d3, idx3 = torch.topk(torch.cdist(xyz, centers), k=3, dim=-1, largest=False)
    w = (1.0 / (d3 ** 2 + 1e-8))
    w = w / w.sum(dim=-1, keepdim=True)
    B, N, _ = idx3.shape
    D = group_feats.shape[-1]
    gathered = torch.gather(group_feats.unsqueeze(1).expand(-1, N, -1, -1), 2, idx3.unsqueeze(-1).expand(-1, -1, -1, D))
    return (gathered * w.unsqueeze(-1)).sum(dim=2)


class PointMAEEncoder(nn.Module):
    def __init__(self, sf_path: Path):
        super().__init__()
        sd = load_file(str(sf_path))
        self.sd = {k.replace("MAE_encoder.", ""): v.to(DEVICE) for k, v in sd.items() if k.startswith("MAE_encoder.")}

    @torch.no_grad()
    def forward_points(self, xyz_raw: torch.Tensor) -> torch.Tensor:
        xyz = xyz_raw - xyz_raw.mean(dim=1, keepdim=True)
        xyz = xyz / torch.linalg.norm(xyz, dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp(min=1e-6)
        B, N, _ = xyz.shape
        G, K = 64, 32
        centers, knn_idx = gpu_fps_and_knn(xyz, G, K)
        neigh = torch.gather(xyz, 1, knn_idx.reshape(B, G * K, 1).expand(-1, -1, 3)).reshape(B, G, K, 3) - centers.unsqueeze(2)
        s = self.sd
        x = F.linear(neigh, s["encoder.local_mlp.lins.0.weight"], s["encoder.local_mlp.lins.0.bias"])
        x = F.relu(F.batch_norm(
            x.reshape(-1, 128), s["encoder.local_mlp.norms.0.module.running_mean"],
            s["encoder.local_mlp.norms.0.module.running_var"], s["encoder.local_mlp.norms.0.module.weight"],
            s["encoder.local_mlp.norms.0.module.bias"], training=False,
        ).reshape(B, G, K, 128))
        x = F.linear(x, s["encoder.local_mlp.lins.1.weight"], s["encoder.local_mlp.lins.1.bias"])
        x = torch.cat([x.amax(dim=2, keepdim=True).expand(-1, -1, K, -1), x], dim=-1)
        x = F.linear(x, s["encoder.global_mlp.lins.0.weight"], s["encoder.global_mlp.lins.0.bias"])
        x = F.relu(F.batch_norm(
            x.reshape(-1, 512), s["encoder.global_mlp.norms.0.module.running_mean"],
            s["encoder.global_mlp.norms.0.module.running_var"], s["encoder.global_mlp.norms.0.module.weight"],
            s["encoder.global_mlp.norms.0.module.bias"], training=False,
        ).reshape(B, G, K, 512))
        h = F.linear(x, s["encoder.global_mlp.lins.1.weight"], s["encoder.global_mlp.lins.1.bias"]).amax(dim=2)
        pe = F.linear(F.gelu(F.linear(centers, s["pos_embed.lins.0.weight"], s["pos_embed.lins.0.bias"])), s["pos_embed.lins.1.weight"], s["pos_embed.lins.1.bias"])
        for i in range(12):
            p = f"blocks.blocks.{i}."
            n1 = F.layer_norm(h + pe, (384,), s[p + "norm1.weight"], s[p + "norm1.bias"])
            q, k, v = F.linear(n1, s[p + "attn.qkv.weight"], s.get(p + "attn.qkv.bias")).reshape(B, G, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind(0)
            h = h + F.linear(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, G, 384), s[p + "attn.proj.weight"], s[p + "attn.proj.bias"])
            n2 = F.layer_norm(h, (384,), s[p + "norm2.weight"], s[p + "norm2.bias"])
            h = h + F.linear(F.gelu(F.linear(n2, s[p + "mlp.lins.0.weight"], s[p + "mlp.lins.0.bias"])), s[p + "mlp.lins.1.weight"], s[p + "mlp.lins.1.bias"])
        h = F.layer_norm(h, (384,), s["norm.weight"], s["norm.bias"])
        return interpolate_to_points(xyz, centers, h)


class Uni3DEncoder(nn.Module):
    def __init__(self, pt_path: Path):
        super().__init__()
        raw = torch.load(str(pt_path), map_location="cpu", weights_only=False)["module"]
        self.sd = {k: v.to(DEVICE, dtype=torch.float32) for k, v in raw.items() if k.startswith("point_encoder.")}

    @torch.no_grad()
    def forward_points(self, xyz_raw: torch.Tensor, rgb_01: torch.Tensor) -> torch.Tensor:
        xyz = xyz_raw - xyz_raw.mean(dim=1, keepdim=True)
        xyz = xyz / torch.linalg.norm(xyz, dim=-1, keepdim=True).amax(dim=1, keepdim=True).clamp(min=1e-6)
        B, N, _ = xyz.shape
        G, K = 64, 32
        centers, knn_idx = gpu_fps_and_knn(xyz, G, K)
        idx_xyz = knn_idx.reshape(B, G * K, 1).expand(-1, -1, 3)
        rel_xyz = torch.gather(xyz, 1, idx_xyz).reshape(B, G, K, 3) - centers.unsqueeze(2)
        grp_rgb = torch.gather(rgb_01, 1, idx_xyz).reshape(B, G, K, 3)
        feat6 = torch.cat([rel_xyz, grp_rgb], dim=-1).permute(0, 1, 3, 2).reshape(B * G, 6, K)
        s = self.sd
        x = F.relu(F.batch_norm(
            F.conv1d(feat6, s["point_encoder.encoder.first_conv.0.weight"], s["point_encoder.encoder.first_conv.0.bias"]),
            s["point_encoder.encoder.first_conv.1.running_mean"], s["point_encoder.encoder.first_conv.1.running_var"],
            s["point_encoder.encoder.first_conv.1.weight"], s["point_encoder.encoder.first_conv.1.bias"], training=False,
        ))
        x = F.conv1d(x, s["point_encoder.encoder.first_conv.3.weight"], s["point_encoder.encoder.first_conv.3.bias"])
        x = torch.cat([x.amax(dim=2, keepdim=True).expand(-1, -1, K), x], dim=1)
        x = F.relu(F.batch_norm(
            F.conv1d(x, s["point_encoder.encoder.second_conv.0.weight"], s["point_encoder.encoder.second_conv.0.bias"]),
            s["point_encoder.encoder.second_conv.1.running_mean"], s["point_encoder.encoder.second_conv.1.running_var"],
            s["point_encoder.encoder.second_conv.1.weight"], s["point_encoder.encoder.second_conv.1.bias"], training=False,
        ))
        tok = F.linear(F.conv1d(x, s["point_encoder.encoder.second_conv.3.weight"], s["point_encoder.encoder.second_conv.3.bias"]).amax(dim=2).reshape(B, G, 512), s["point_encoder.encoder2trans.weight"], s["point_encoder.encoder2trans.bias"])
        pe = F.linear(F.gelu(F.linear(centers, s["point_encoder.pos_embed.0.weight"], s["point_encoder.pos_embed.0.bias"])), s["point_encoder.pos_embed.2.weight"], s["point_encoder.pos_embed.2.bias"])
        h = torch.cat([s["point_encoder.cls_token"].expand(B, -1, -1), tok], dim=1) + torch.cat([s["point_encoder.cls_pos"].expand(B, -1, -1), pe], dim=1)
        for i in range(12):
            p = f"point_encoder.visual.blocks.{i}."
            n1 = F.layer_norm(h, (384,), s[p + "norm1.weight"], s[p + "norm1.bias"])
            qkv_b = torch.cat([s[p + "attn.q_bias"], torch.zeros_like(s[p + "attn.q_bias"]), s[p + "attn.v_bias"]], dim=0)
            q, k, v = F.linear(n1, s[p + "attn.qkv.weight"], qkv_b).reshape(B, 65, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind(0)
            h = h + F.linear(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, 65, 384), s[p + "attn.proj.weight"], s[p + "attn.proj.bias"])
            n2 = F.layer_norm(h, (384,), s[p + "norm2.weight"], s[p + "norm2.bias"])
            x1, x2 = F.linear(n2, s[p + "mlp.fc1.weight"], s[p + "mlp.fc1.bias"]).chunk(2, dim=-1)
            h = h + F.linear(F.silu(x1) * x2, s[p + "mlp.fc2.weight"], s[p + "mlp.fc2.bias"])
        h = F.layer_norm(h[:, 1:, :], (384,), s["point_encoder.visual.fc_norm.weight"], s["point_encoder.visual.fc_norm.bias"])
        return interpolate_to_points(xyz, centers, F.linear(h, s["point_encoder.trans2embed.weight"], s["point_encoder.trans2embed.bias"]))


def project_world_to_scene_uv(
    xyz_w: np.ndarray,
    img_h: int,
    img_w: int,
    cam_eye: np.ndarray = SCENE_EYE,
    cam_lookat: np.ndarray = SCENE_LOOKAT,
    cam_up: np.ndarray = SCENE_UP,
    cam_hfov_deg: float = SCENE_HFOV_DEG,
) -> np.ndarray:
    fwd = cam_lookat - cam_eye
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, cam_up)
    right = right / np.linalg.norm(right)
    up = np.cross(right, fwd)
    d = xyz_w - cam_eye
    zc = np.clip(d @ fwd, 0.05, None)
    tan_h = math.tan(math.radians(cam_hfov_deg * 0.5))
    tan_v = (float(img_h) / float(img_w)) * tan_h
    u_norm = np.clip((d @ right) / (zc * tan_h), -1.0, 1.0)
    v_norm = np.clip(-(d @ up) / (zc * tan_v), -1.0, 1.0)
    return np.stack([u_norm, v_norm], axis=-1).astype(np.float32)


def eig_svd(tokens_flat: torch.Tensor):
    mean_v = tokens_flat.mean(dim=0, keepdim=True)
    Xc = tokens_flat - mean_v
    cov = (Xc.T @ Xc) / max(1, Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov.to(torch.float64))
    eigvals = torch.clamp(eigvals.flip(0), min=1e-12)
    V = eigvecs.flip(1).to(torch.float32)
    svals = torch.sqrt(eigvals).cpu().numpy()
    p = svals / (svals.sum() + 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    top5_pct = float((eigvals[:5].sum() / eigvals.sum()).item() * 100.0)
    return mean_v, V, svals, eff_rank, top5_pct


def ridge_r2(X_feat: torch.Tensor, Y_true: torch.Tensor, split_idx: int, lam: float = 10.0) -> float:
    Z = torch.cat([X_feat, torch.ones(X_feat.shape[0], 1, device=X_feat.device)], dim=1)
    Z_tr, Z_te = Z[:split_idx], Z[split_idx:]
    Y_tr, Y_te = Y_true[:split_idx], Y_true[split_idx:]
    reg = lam * torch.eye(Z.shape[1], device=Z.device)
    reg[-1, -1] = 0.0
    W = torch.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ Y_tr)
    pred = Z_te @ W
    ss_res = ((Y_te - pred) ** 2).sum()
    ss_tot = ((Y_te - Y_te.mean(dim=0, keepdim=True)) ** 2).sum() + 1e-8
    return float(torch.clamp(1.0 - ss_res / ss_tot, -1.0, 1.0).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=2, help="Temporal stride for synchronized multimodal cache.")
    ap.add_argument("--cam-eye", type=float, nargs=3, default=list(SCENE_EYE))
    ap.add_argument("--cam-lookat", type=float, nargs=3, default=list(SCENE_LOOKAT))
    ap.add_argument("--cam-up", type=float, nargs=3, default=list(SCENE_UP))
    ap.add_argument("--cam-fov", type=float, default=SCENE_HFOV_DEG)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cam_eye_np = np.array(args.cam_eye, dtype=np.float32)
    cam_lookat_np = np.array(args.cam_lookat, dtype=np.float32)
    cam_up_np = np.array(args.cam_up, dtype=np.float32)

    # 1. Load synchronized frames across ALL episodes
    ep_names = []
    sc_all, wr_all, pc_all = [], [], []
    tac_cur_all, tac_prev_all, tac_bg_all, tac_dep_all = [], [], [], []
    jf_all, aud_win_all, ep_id_all, step_id_all = [], [], [], []
    aud_full_mels, aud_full_forces = [], []

    best_score = -1.0
    best_sync_idx = 0
    best_ep_idx = 0
    best_step = 0
    min_ep_len = 999999

    with h5py.File(args.h5, "r") as f:
        ep_names = sorted([k for k in f.keys() if k.startswith("episode_")])
        for ei, ek in enumerate(ep_names):
            min_ep_len = min(min_ep_len, f[ek]["action"].shape[0])
        L_aud = min(512, (min_ep_len // 4) * 4)

        cursor = 0
        for ei, ek in enumerate(ep_names):
            ep = f[ek]
            T = ep["action"].shape[0]
            sc = ep["observation.images.scene"][:]
            wr = ep["observation.images.wrist"][:]
            pc = ep["observation.sensors/pointcloud_fused:workspace/values"][:]
            tl = ep["observation.sensors/tactile:pad_left/values"][:]
            tr = ep["observation.sensors/tactile:pad_right/values"][:]
            td_l = ep["observation.sensors/tactile_depth:pad_left/values"][..., 0]
            td_r = ep["observation.sensors/tactile_depth:pad_right/values"][..., 0]
            jf = ep["observation.sensors/force:jaw_6d/values"][:]
            aud_raw = ep["observation.sensors/audio:mic/values"][..., 0]  # (T, 64, 16)

            # Pick whichever finger pad has clearer localized contact (0.25 < contact_frac < 0.85 preferred!)
            aud_full_mels.append(aud_raw[:L_aud, :, -1].T)
            aud_full_forces.append(np.linalg.norm(jf[:L_aud, :3], axis=1))

            for t in range(0, T, args.stride):
                # Use left pad consistently across dataset, score localized rich indentation
                d_mm = td_l[t] * 1000.0
                c_frac = float((d_mm > 0.08).mean())
                f_n = float(np.linalg.norm(jf[t, :3]))
                # Favor rich localized 3D imprint (not empty, and ideally partial pad geometry + strong force)
                loc_bonus = 1.5 if (0.08 < c_frac < 0.85) else (0.9 if c_frac >= 0.85 else 0.0)
                sc_val = float(d_mm.max()) * loc_bonus + 0.04 * f_n + 0.5 * float(d_mm.std())
                if sc_val > best_score and t > 20 and float(d_mm.max()) > 0.5:
                    best_score = sc_val
                    best_sync_idx = cursor
                    best_ep_idx = ei
                    best_step = t

                sc_all.append(sc[t])
                wr_all.append(wr[t])
                pc_all.append(pc[t])
                tac_cur_all.append(tl[t])
                tac_prev_all.append(tl[max(0, t - 5)])
                tac_bg_all.append(tl[0])
                tac_dep_all.append(td_l[t])
                jf_all.append(jf[t])
                aud_win_all.append(aud_raw[t])  # (64, 16) local causal audio window!
                ep_id_all.append(ei)
                step_id_all.append(t)
                cursor += 1

    sc_arr = np.stack(sc_all)
    wr_arr = np.stack(wr_all)
    pc_arr = np.stack(pc_all)
    tac_cur = np.stack(tac_cur_all)
    tac_prev = np.stack(tac_prev_all)
    tac_bg = np.stack(tac_bg_all)
    tac_dep = np.stack(tac_dep_all)
    jf_arr = np.stack(jf_all)
    aud_win = np.stack(aud_win_all)
    ep_ids = np.array(ep_id_all, dtype=np.int32)
    step_ids = np.array(step_id_all, dtype=np.int32)
    aud_mels = np.stack(aud_full_mels)
    aud_forces = np.stack(aud_full_forces)

    N_sync = len(sc_arr)
    n_eps = len(ep_names)
    train_ep_cut = max(1, int(round(0.75 * n_eps)))
    split_sync = int(np.searchsorted(ep_ids, train_ep_cut))
    print(f"Loaded {n_eps} episodes -> N_sync={N_sync} synchronized multimodal steps (split={split_sync}).")
    print(f"Selected showcase keyframe: ep={best_ep_idx} (step={best_step}, sync_idx={best_sync_idx}, max_depth={tac_dep[best_sync_idx].max()*1000:.2f}mm)")

    # 2. Load all 9 Frozen Pretrained Encoders
    dinov3 = TimmViTGrid("vit_base_patch16_dinov3.lvd1689m").to(DEVICE).eval()
    siglip2 = TimmViTGrid("vit_base_patch16_siglip_224.v2_webli").to(DEVICE).eval()
    sparsh_dino = load_sparsh("dino")
    sparsh_mae = load_sparsh("mae")
    anytouch = AnyTouchViT(next((HUB / "models--sxx1012--anytouchcheckpoint").rglob("checkpoint.pth"))).to(DEVICE).eval()
    pmae = PointMAEEncoder(next((HUB / "models--torch-pointcloud--point-mae-base.pretrain.yatian-pang").rglob("*.safetensors")))
    uni3d = Uni3DEncoder(next((HUB / "models--BAAI--Uni3D").rglob("model.pt")))
    ast_model = ASTModel.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").to(DEVICE).eval()
    whisper_enc = WhisperModel.from_pretrained("openai/whisper-base").encoder.to(DEVICE).eval()

    @torch.no_grad()
    def batch_vit2d(model: TimmViTGrid, imgs_u8: np.ndarray, bs: int = 64) -> np.ndarray:
        outs = []
        for i in range(0, len(imgs_u8), bs):
            b = F.interpolate(torch.from_numpy(imgs_u8[i:i+bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0, size=(224, 224), mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(model.forward_grid(b, 14, 14).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def batch_sparsh(model: SparshViTBase, bs: int = 64) -> np.ndarray:
        outs = []
        for i in range(0, N_sync, bs):
            c = torch.from_numpy(tac_cur[i:i+bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            p = torch.from_numpy(tac_prev[i:i+bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            bg = torch.from_numpy(tac_bg[i:i+bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0
            x6 = torch.cat([torch.clamp((c - bg) + 0.5, 0.0, 1.0), torch.clamp((p - bg) + 0.5, 0.0, 1.0)], dim=1)
            x6 = (F.interpolate(x6, size=(224, 224), mode="bilinear", align_corners=False) - 0.5) / 0.25
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(model.forward_spatial(x6).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def batch_anytouch(bs: int = 64) -> np.ndarray:
        cm = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEVICE).view(1, 3, 1, 1)
        cs = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEVICE).view(1, 3, 1, 1)
        outs = []
        for i in range(0, N_sync, bs):
            c = F.interpolate(torch.from_numpy(tac_cur[i:i+bs]).permute(0, 3, 1, 2).to(DEVICE, dtype=torch.float32) / 255.0, size=(224, 224), mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outs.append(anytouch.forward_spatial((c - cm) / cs, sensor_id=0).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def batch_3d(kind: str, bs: int = 64) -> np.ndarray:
        outs = []
        for i in range(0, N_sync, bs):
            b = torch.from_numpy(pc_arr[i:i+bs]).to(DEVICE, dtype=torch.float32)
            outs.append((pmae.forward_points(b[:, :, :3]) if kind == "pmae" else uni3d.forward_points(b[:, :, :3], b[:, :, 3:])).cpu().numpy())
        return np.concatenate(outs, axis=0)

    def lift_2d_to_3d(grid2d_all: np.ndarray) -> np.ndarray:
        uv = project_world_to_scene_uv(
            pc_arr[:, :, :3], sc_arr.shape[1], sc_arr.shape[2],
            cam_eye=cam_eye_np, cam_lookat=cam_lookat_np, cam_up=cam_up_np, cam_hfov_deg=float(args.cam_fov)
        )
        outs = []
        for i in range(0, N_sync, 64):
            f_chw = torch.from_numpy(grid2d_all[i:i+64]).permute(0, 3, 1, 2).to(DEVICE)
            uv_b = torch.from_numpy(uv[i:i+64]).to(DEVICE).unsqueeze(2)
            s = F.grid_sample(f_chw, uv_b, mode="bilinear", padding_mode="border", align_corners=False)
            outs.append(s.squeeze(-1).permute(0, 2, 1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    # Extract ALL synchronized spatial tokens!
    print("Extracting RGB Scene & Wrist tokens...")
    tok_sc_dino = batch_vit2d(dinov3, sc_arr)
    tok_sc_sig = batch_vit2d(siglip2, sc_arr)
    tok_wr_dino = batch_vit2d(dinov3, wr_arr)
    tok_wr_sig = batch_vit2d(siglip2, wr_arr)

    print("Extracting Tactile tokens (Sparsh-DINO, Sparsh-MAE, AnyTouch, DINOv3, SigLIP2)...")
    tok_tac_sdino = batch_sparsh(sparsh_dino)
    tok_tac_smae = batch_sparsh(sparsh_mae)
    tok_tac_any = batch_anytouch()
    tok_tac_dino = batch_vit2d(dinov3, tac_cur)
    tok_tac_sig = batch_vit2d(siglip2, tac_cur)

    print("Extracting 3D PointCloud tokens (Point-MAE, Uni3D-S, 2D-Lifted DINOv3/SigLIP2)...")
    tok_pc_pmae = batch_3d("pmae")
    tok_pc_uni = batch_3d("uni3d")
    tok_pc_dino = lift_2d_to_3d(tok_sc_dino)
    tok_pc_sig = lift_2d_to_3d(tok_sc_sig)

    print("Extracting Full-Episode & Per-Step Audio tokens (AST, Whisper, DINOv3, SigLIP2)...")
    @torch.no_grad()
    def extract_audio_all():
        x = torch.from_numpy(aud_mels).unsqueeze(1).to(DEVICE, dtype=torch.float32)
        xn = (x - x.mean()) / (x.std() + 1e-6)
        # AST (E, 12, 101, 768)
        x_ast = F.interpolate(xn, size=(128, 1024), mode="bilinear", align_corners=False).squeeze(1).transpose(1, 2)
        ast_ep = ast_model(input_values=x_ast).last_hidden_state[:, 2:, :].reshape(n_eps, 12, 101, 768).cpu().numpy()
        # Whisper (E, 12, L_aud, 512)
        x_w = F.interpolate(xn, size=(80, L_aud * 2), mode="bilinear", align_corners=False).squeeze(1)
        pad = torch.zeros(n_eps, 80, 3000, device=DEVICE, dtype=torch.float32)
        pad[:, :, : L_aud * 2] = x_w
        wh_1d = whisper_enc(pad).last_hidden_state[:, :L_aud, :].cpu().numpy()
        wh_ep = np.repeat(wh_1d[:, None, :, :], 12, axis=1)
        # 2D ViT on Mel
        xmin, xmax = x.amin(dim=(2, 3), keepdim=True), x.amax(dim=(2, 3), keepdim=True)
        x01 = F.interpolate(((x - xmin) / (xmax - xmin + 1e-6)).repeat(1, 3, 1, 1), size=(224, 448), mode="bilinear", align_corners=False)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dino_ep = dinov3.forward_grid(x01, 14, 28).float().cpu().numpy()
            sig_ep = siglip2.forward_grid(x01, 14, 28).float().cpu().numpy()
        return ast_ep, wh_ep, dino_ep, sig_ep

    aud_ast_ep, aud_wh_ep, aud_dino_ep, aud_sig_ep = extract_audio_all()

    # Interpolate episode audio temporal tokens onto exact synchronized (ep_ids, step_ids) for Part II cross-modal CKA & AJIVE!
    def sync_audio_from_ep(ep_grid: np.ndarray) -> np.ndarray:
        # ep_grid: (E, Fg, Tg, D) -> pool mean+std over freq -> (E, Tg, 2D) -> sample at step_id / L_aud
        f_mean = ep_grid.mean(axis=1)
        f_max = ep_grid.max(axis=1)
        cat = np.concatenate([f_mean, f_max], axis=-1)  # (E, Tg, 2D)
        Tg = cat.shape[1]
        out_sync = np.zeros((N_sync, cat.shape[-1]), dtype=np.float32)
        for idx in range(N_sync):
            ei = ep_ids[idx]
            pos = min(Tg - 1, int(round((step_ids[idx] / max(1, L_aud - 1)) * (Tg - 1))))
            out_sync[idx] = cat[ei, pos]
        return out_sync

    def pool_spatial_frame(grid_4d: np.ndarray) -> np.ndarray:
        # Concatenate spatial mean + spatial std to preserve both global activation & spatial contrast
        return np.concatenate([grid_4d.mean(axis=(1, 2)), grid_4d.std(axis=(1, 2))], axis=-1).astype(np.float32)

    def pool_pc_frame(pts_3d: np.ndarray) -> np.ndarray:
        return np.concatenate([pts_3d.mean(axis=1), pts_3d.std(axis=1)], axis=-1).astype(np.float32)

    # Save synchronized cache for Part II (Cross-Modal CKA, mNN, CCA, AJIVE)!
    active_tac_mask = (tac_dep.max(axis=(1, 2)) * 1000.0 > 0.08) | (np.linalg.norm(jf_arr[:, :3], axis=1) > 0.5)
    np.savez(
        args.out / "cached_multimodal_embeddings.npz",
        ep_ids=ep_ids,
        step_ids=step_ids,
        split_sync=np.array(split_sync),
        best_sync_idx=np.array(best_sync_idx),
        best_ep_idx=np.array(best_ep_idx),
        best_step=np.array(best_step),
        active_tac_mask=active_tac_mask,
        jf_arr=jf_arr,
        tac_dep_max_mm=(tac_dep.max(axis=(1, 2)) * 1000.0).astype(np.float32),
        tac_dep_mean_mm=(tac_dep.mean(axis=(1, 2)) * 1000.0).astype(np.float32),
        aud_hf_step=aud_win[:, 32:, -1].mean(axis=1).astype(np.float32),
        pc_centroid=pc_arr[:, :, :3].mean(axis=1).astype(np.float32),
        # Frame-level synchronized embeddings (N_sync, D_m) across all 11 encoders:
        z_scene_dinov3=pool_spatial_frame(tok_sc_dino),
        z_scene_siglip2=pool_spatial_frame(tok_sc_sig),
        z_wrist_dinov3=pool_spatial_frame(tok_wr_dino),
        z_wrist_siglip2=pool_spatial_frame(tok_wr_sig),
        z_pc_pointmae=pool_pc_frame(tok_pc_pmae),
        z_pc_uni3d=pool_pc_frame(tok_pc_uni),
        z_tac_sparsh_dino=pool_spatial_frame(tok_tac_sdino),
        z_tac_sparsh_mae=pool_spatial_frame(tok_tac_smae),
        z_tac_anytouch=pool_spatial_frame(tok_tac_any),
        z_tac_dinov3=pool_spatial_frame(tok_tac_dino),
        z_tac_siglip2=pool_spatial_frame(tok_tac_sig),
        z_aud_ast=sync_audio_from_ep(aud_ast_ep),
        z_aud_whisper=sync_audio_from_ep(aud_wh_ep),
        # Dense spatial tokens on contact subset & showcase frame for spatial CCA (Fig 6):
        cca_tac_sdino=tok_tac_sdino[active_tac_mask],
        cca_tac_dino=tok_tac_dino[active_tac_mask],
        cca_tac_depth=tac_dep[active_tac_mask],
        kf_tac_rgb=tac_cur[best_sync_idx],
        kf_tac_bg=tac_bg[best_sync_idx],
        kf_tac_depth=tac_dep[best_sync_idx],
        kf_tac_sdino=tok_tac_sdino[best_sync_idx],
        kf_tac_dino=tok_tac_dino[best_sync_idx],
        # Subsampled 3D point tokens for 3D spatial CCA (Fig 6):
        cca_pc_pmae=tok_pc_pmae[::3],
        cca_pc_dino=tok_pc_dino[::3],
        cca_pc_xyz=pc_arr[::3, :, :3],
        kf_pc_xyz=pc_arr[best_sync_idx, :, :3],
        kf_pc_rgb=pc_arr[best_sync_idx, :, 3:],
        kf_pc_pmae=tok_pc_pmae[best_sync_idx],
        kf_pc_dino=tok_pc_dino[best_sync_idx],
        kf_scene_rgb=sc_arr[best_sync_idx],
        kf_wrist_rgb=wr_arr[best_sync_idx],
    )
    print("Saved cached_multimodal_embeddings.npz")

    # ===================== 3. Render Polished Figures 1..4 =====================
    def draw_2d_cell(ax, g2d: np.ndarray):
        vm = np.percentile(np.abs(g2d), 97) + 1e-6
        ax.imshow(g2d, cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#cbd5e1")
            sp.set_linewidth(0.8)

    summary_part1 = {"rgb": {}, "tactile": {}, "pointcloud": {}, "audio": {}}

    # --- FIG 1: RGB Vision ---
    fig = plt.figure(figsize=(15.6, 8.2), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(4, 7, width_ratios=[1.48, 0.12, 1, 1, 1, 1, 1], wspace=0.14, hspace=0.35)
    fig.suptitle("Observation Scaling Law — Single-Modality I: 2D RGB Vision Spatial Subspace  (X − X̄ = U Σ Vᵀ)", fontsize=14, fontweight="bold", y=0.97, color="#0f172a")
    ax_s = fig.add_subplot(gs[0:2, 0]); ax_s.imshow(sc_arr[best_sync_idx]); ax_s.set_title(f"Third-Person Scene (D455)\nEp {best_ep_idx:02d} · Step {best_step}", fontsize=10, fontweight="bold"); ax_s.axis("off")
    ax_w = fig.add_subplot(gs[2:4, 0]); ax_w.imshow(wr_arr[best_sync_idx]); ax_w.set_title(f"Wrist Camera (D405)\nClose-Range Grasp View", fontsize=10, fontweight="bold"); ax_w.axis("off")

    for r_i, (label, toks) in enumerate([
        ("Scene · DINOv3 (g=14, d=768)", tok_sc_dino),
        ("Scene · SigLIP2 (g=14, d=768)", tok_sc_sig),
        ("Wrist · DINOv3 (g=14, d=768)", tok_wr_dino),
        ("Wrist · SigLIP2 (g=14, d=768)", tok_wr_sig),
    ]):
        mv, V, sv, er, t5 = eig_svd(torch.from_numpy(toks.reshape(-1, toks.shape[-1])).to(DEVICE))
        summary_part1["rgb"][label] = {"eff_rank": er, "top5_var_pct": t5}
        proj = ((torch.from_numpy(toks[best_sync_idx]).to(DEVICE) - mv.view(1, 1, -1)) @ V[:, :5]).cpu().numpy()
        for c_i in range(5):
            ax = fig.add_subplot(gs[r_i, c_i + 2])
            draw_2d_cell(ax, proj[:, :, c_i])
            if c_i == 2:
                ax.set_title(f"{label}  [EffRank={er:.1f} | Top5Var={t5:.1f}%]", fontsize=10.2, fontweight="bold", pad=5)
            if r_i == 3:
                ax.set_xlabel(f"⟨x − x̄, v_{c_i+1}⟩", fontsize=10, labelpad=4)
    fig.savefig(args.out / "fig1_rgb_vision_svd.png", bbox_inches="tight", dpi=260)
    plt.close(fig)

    # --- FIG 2: Calibrated High-Res Taxim GelSight Tactile (Zero Overlap Layout!) ---
    fig = plt.figure(figsize=(18.4, 11.4), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(5, 9, width_ratios=[1.42, 0.12, 1, 1, 1, 1, 1, 0.46, 1.45], wspace=0.14, hspace=0.38)
    fig.suptitle("Observation Scaling Law — Single-Modality II: Calibrated Taxim GelSight Subspace  (OpenViTac Tactile vs. 2D Vision)", fontsize=14, fontweight="bold", y=0.975, color="#0f172a")

    ax_tr = fig.add_subplot(gs[0:2, 0]); ax_tr.imshow(tac_cur[best_sync_idx]); ax_tr.set_title(f"Taxim GelSight Mini RGB\n({tac_cur.shape[2]}×{tac_cur.shape[1]} · 9×7 Markers · t={best_step})", fontsize=9.8, fontweight="bold"); ax_tr.axis("off")
    dv = np.clip((tac_cur[best_sync_idx].astype(np.float32) - tac_bg[best_sync_idx].astype(np.float32)) * 4.0 + 128, 0, 255).astype(np.uint8)
    ax_td = fig.add_subplot(gs[2:3, 0]); ax_td.imshow(dv); ax_td.set_title("Photometric Difference ΔI = I_t − I_0\n(4× Contrast Enhanced)", fontsize=9.5, fontweight="bold"); ax_td.axis("off")
    ax_tg = fig.add_subplot(gs[3:5, 0]); gmm = tac_dep[best_sync_idx] * 1000.0
    im_g = ax_tg.imshow(gmm, cmap="magma")
    ax_tg.set_title(f"Ground-Truth 3D Indentation\n(Peak {gmm.max():.2f} mm · |F|={np.linalg.norm(jf_arr[best_sync_idx,:3]):.1f} N)", fontsize=9.5, fontweight="bold", color="#9a3412"); ax_tg.axis("off")
    plt.colorbar(im_g, ax=ax_tg, fraction=0.046, pad=0.03, label="mm")

    tac_rows = [
        ("Sparsh-DINO (Tactile SSL)", tok_tac_sdino),
        ("Sparsh-MAE (Tactile MAE)", tok_tac_smae),
        ("AnyTouch (Multi-Tactile ViT)", tok_tac_any),
        ("DINOv3 (Generic 2D Vision)", tok_tac_dino),
        ("SigLIP2 (Generic VLM Vision)", tok_tac_sig),
    ]
    tac_idx_sub = np.where(active_tac_mask)[0]
    split_tac_sub = int(np.searchsorted(ep_ids[tac_idx_sub], train_ep_cut))

    for r_i, (label, toks) in enumerate(tac_rows):
        sub_toks = toks[tac_idx_sub]
        g = sub_toks.shape[1]
        D = sub_toks.shape[-1]
        X_sub = torch.from_numpy(sub_toks.reshape(-1, D)).to(DEVICE)
        mv, V, sv, er, t5 = eig_svd(X_sub)
        # Depth map R² on active contact subset
        dm = F.interpolate(torch.from_numpy(tac_dep[tac_idx_sub]).unsqueeze(1).to(DEVICE), size=(g, g), mode="area").permute(0, 2, 3, 1).reshape(-1, 1) * 1000.0
        d_r2 = ridge_r2((X_sub - mv) @ V[:, :64], dm, split_tac_sub * g * g, lam=10.0)
        # 3D Jaw Force R²
        tf_c = torch.from_numpy(sub_toks).to(DEVICE) - mv.view(1, 1, 1, D)
        zf = torch.cat([tf_c.mean(dim=(1, 2)) @ V[:, :32], tf_c.amax(dim=(1, 2)) @ V[:, :32]], dim=1)
        f_r2 = ridge_r2(zf, torch.from_numpy(jf_arr[tac_idx_sub, :3]).to(DEVICE), split_tac_sub, lam=10.0)

        summary_part1["tactile"][label] = {"grid": g, "dim": D, "eff_rank": er, "depth_r2": d_r2, "force_r2": f_r2, "svals": sv[:32].tolist()}
        proj = ((torch.from_numpy(toks[best_sync_idx]).to(DEVICE) - mv.view(1, 1, D)) @ V[:, :5]).cpu().numpy()
        # Orient sign so peak depth spot is positive
        pk_ij = np.unravel_index(np.argmax(F.interpolate(torch.from_numpy(gmm[None, None]), size=(g, g), mode="area")[0, 0].numpy()), (g, g))
        for k in range(5):
            if proj[pk_ij[0], pk_ij[1], k] < 0:
                proj[:, :, k] *= -1.0
        tcol = "#0f766e" if r_i < 3 else "#b91c1c"
        for c_i in range(5):
            ax = fig.add_subplot(gs[r_i, c_i + 2])
            draw_2d_cell(ax, proj[:, :, c_i])
            if c_i == 2:
                ax.set_title(f"{label} (g={g}, d={D})  [Depth R²={d_r2:.2f} | Force R²={f_r2:.2f}]", fontsize=9.8, fontweight="bold", pad=5, color=tcol)
            if r_i == 4:
                ax.set_xlabel(f"⟨x − x̄, v_{c_i+1}⟩", fontsize=10, labelpad=4)

    gs_rt = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 8], hspace=0.42)
    ax_bt = fig.add_subplot(gs_rt[0])
    s_names = ["Sparsh-DINO", "Sparsh-MAE", "AnyTouch", "DINOv3 (2D)", "SigLIP2 (VLM)"]
    yt = np.arange(5)
    ax_bt.barh(yt - 0.17, [max(0, summary_part1["tactile"][r[0]]["depth_r2"]) for r in tac_rows], height=0.32, color="#0ea5e9", label="3D Indentation R²")
    ax_bt.barh(yt + 0.17, [max(0, summary_part1["tactile"][r[0]]["force_r2"]) for r in tac_rows], height=0.32, color="#f97316", label="3D Jaw Force R²")
    ax_bt.set_yticks(yt); ax_bt.set_yticklabels(s_names, fontsize=8.8); ax_bt.invert_yaxis()
    ax_bt.set_xlim(0, 1.04); ax_bt.set_xlabel("Held-out Linear Probe R²", fontsize=9); ax_bt.set_title("Tactile Physical Grounding", fontsize=10, fontweight="bold")
    ax_bt.grid(axis="x", alpha=0.3); ax_bt.legend(loc="lower right", fontsize=7.8)

    ax_st = fig.add_subplot(gs_rt[1])
    cols_t = ["#0d9488", "#14b8a6", "#0284c7", "#dc2626", "#9333ea"]
    for idx_l, (label, _) in enumerate(tac_rows):
        sv = np.array(summary_part1["tactile"][label]["svals"]); sv = sv / sv[0]
        ax_st.plot(np.arange(1, len(sv) + 1), sv, "-" if idx_l < 3 else "--", lw=1.8, color=cols_t[idx_l], label=s_names[idx_l])
    ax_st.set_yscale("log"); ax_st.set_xlabel("Singular Index k", fontsize=9); ax_st.set_ylabel("σ_k / σ_1", fontsize=9)
    ax_st.set_title("Tactile Singular Spectrum", fontsize=10, fontweight="bold"); ax_st.grid(True, alpha=0.3); ax_st.legend(fontsize=7.5)
    fig.savefig(args.out / "fig2_gelsight_tactile_svd.png", bbox_inches="tight", dpi=260)
    plt.close(fig)

    # --- FIG 3: 3D PointCloud Native 3D vs 2D-Lifted ---
    fig = plt.figure(figsize=(18.2, 9.8), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(4, 9, width_ratios=[1.38, 0.10, 1, 1, 1, 1, 1, 0.42, 1.45], wspace=0.14, hspace=0.35)
    fig.suptitle("Observation Scaling Law — Single-Modality III: 3D PointCloud Subspace  (Native 3D Encoders vs. 2D-Lifted Vision)", fontsize=14, fontweight="bold", y=0.975, color="#0f172a")

    txyz = pc_arr[best_sync_idx, :, :3]
    trgb = np.clip(pc_arr[best_sync_idx, :, 3:], 0.0, 1.0)
    def draw_pc(ax, c_vals, cmap=None, vm=None):
        if cmap is None:
            ax.scatter(txyz[:, 0], txyz[:, 1], txyz[:, 2], c=c_vals, s=11, alpha=0.92, edgecolors="none")
        else:
            ax.scatter(txyz[:, 0], txyz[:, 1], txyz[:, 2], c=c_vals, cmap=cmap, vmin=-vm, vmax=vm, s=11, alpha=0.92, edgecolors="none")
        ax.view_init(elev=26, azim=-48)
        ax.set_xlim(txyz[:, 0].min() - 0.03, txyz[:, 0].max() + 0.03)
        ax.set_ylim(txyz[:, 1].min() - 0.03, txyz[:, 1].max() + 0.03)
        ax.set_zlim(txyz[:, 2].min() - 0.02, txyz[:, 2].max() + 0.04)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False; ax.grid(False)

    ax_pi = fig.add_subplot(gs[0:2, 0]); ax_pi.imshow(sc_arr[best_sync_idx]); ax_pi.set_title(f"Calibrated Scene View (D455)\nEp {best_ep_idx:02d} · Step {best_step}", fontsize=10, fontweight="bold"); ax_pi.axis("off")
    ax_pp = fig.add_subplot(gs[2:4, 0], projection="3d"); draw_pc(ax_pp, trgb); ax_pp.set_title("Fused Workspace PointCloud\n(N=512 · True XYZ+RGB)", fontsize=10, fontweight="bold")

    pc_rows = [
        ("Point-MAE (Native 3D SSL)", tok_pc_pmae),
        ("Uni3D-S (Native 3D XYZ+RGB)", tok_pc_uni),
        ("2D-Lifted DINOv3 (Ray Backproj)", tok_pc_dino),
        ("2D-Lifted SigLIP2 (Ray Backproj)", tok_pc_sig),
    ]
    P_pts = pc_arr.shape[1]
    Y_xyz_all = torch.from_numpy(pc_arr[:, :, :3].reshape(-1, 3)).to(DEVICE)
    for r_i, (label, toks) in enumerate(pc_rows):
        D = toks.shape[-1]
        X_all = torch.from_numpy(toks.reshape(-1, D)).to(DEVICE)
        mv, V, sv, er, _ = eig_svd(X_all)
        Xp = (X_all - mv) @ V[:, :64]
        xyz_r2 = ridge_r2(Xp, Y_xyz_all, split_sync * P_pts, lam=10.0)
        z_r2 = ridge_r2(Xp, Y_xyz_all[:, 2:3], split_sync * P_pts, lam=10.0)
        summary_part1["pointcloud"][label] = {"dim": D, "eff_rank": er, "xyz_r2": xyz_r2, "z_r2": z_r2, "svals": sv[:32].tolist()}
        proj = ((torch.from_numpy(toks[best_sync_idx]).to(DEVICE) - mv) @ V[:, :5]).cpu().numpy()
        for k in range(5):
            if np.corrcoef(proj[:, k], txyz[:, 2])[0, 1] < 0:
                proj[:, k] *= -1.0
        tcol = "#0f766e" if r_i < 2 else "#b91c1c"
        for c_i in range(5):
            ax = fig.add_subplot(gs[r_i, c_i + 2], projection="3d")
            vm = np.percentile(np.abs(proj[:, c_i]), 96) + 1e-6
            draw_pc(ax, proj[:, c_i], cmap="RdBu_r", vm=vm)
            if c_i == 2:
                ax.set_title(f"{label} (d={D})  [3D XYZ R²={xyz_r2:.2f} | Z-Height R²={z_r2:.2f}]", fontsize=9.8, fontweight="bold", pad=2, color=tcol)
            if r_i == 3:
                ax.text2D(0.5, -0.06, f"⟨x_p − x̄, v_{c_i+1}⟩", transform=ax.transAxes, ha="center", fontsize=9.8)

    gs_rp = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 8], hspace=0.42)
    ax_bp = fig.add_subplot(gs_rp[0])
    sp_names = ["Point-MAE", "Uni3D-S", "Lifted DINOv3", "Lifted SigLIP2"]
    yp = np.arange(4)
    ax_bp.barh(yp - 0.17, [summary_part1["pointcloud"][r[0]]["xyz_r2"] for r in pc_rows], height=0.32, color="#0ea5e9", label="3D XYZ R²")
    ax_bp.barh(yp + 0.17, [summary_part1["pointcloud"][r[0]]["z_r2"] for r in pc_rows], height=0.32, color="#10b981", label="Z-Height R²")
    ax_bp.set_yticks(yp); ax_bp.set_yticklabels(sp_names, fontsize=8.8); ax_bp.invert_yaxis(); ax_bp.set_xlim(0, 1.04)
    ax_bp.set_xlabel("Held-out 3D Metric Probe R²", fontsize=9); ax_bp.set_title("Euclidean 3D Fidelity", fontsize=10, fontweight="bold")
    ax_bp.grid(axis="x", alpha=0.3); ax_bp.legend(loc="lower right", fontsize=7.8)

    ax_sp = fig.add_subplot(gs_rp[1])
    cp = ["#0d9488", "#0284c7", "#dc2626", "#9333ea"]
    for idx_l, (label, _) in enumerate(pc_rows):
        sv = np.array(summary_part1["pointcloud"][label]["svals"]); sv = sv / sv[0]
        ax_sp.plot(np.arange(1, len(sv) + 1), sv, "-" if idx_l < 2 else "--", lw=1.8, color=cp[idx_l], label=sp_names[idx_l])
    ax_sp.set_yscale("log"); ax_sp.set_xlabel("Singular Index k", fontsize=9); ax_sp.set_ylabel("σ_k / σ_1", fontsize=9)
    ax_sp.set_title("3D Singular Spectrum", fontsize=10, fontweight="bold"); ax_sp.grid(True, alpha=0.3); ax_sp.legend(fontsize=7.5)
    fig.savefig(args.out / "fig3_pointcloud_3d_vs_2d_svd.png", bbox_inches="tight", dpi=260)
    plt.close(fig)

    # --- FIG 4: Contact Audio ---
    fig = plt.figure(figsize=(18.2, 9.4), dpi=260, facecolor="white")
    gs = gridspec.GridSpec(4, 9, width_ratios=[1.52, 0.12, 1, 1, 1, 1, 1, 0.42, 1.45], wspace=0.14, hspace=0.40)
    fig.suptitle("Observation Scaling Law — Single-Modality IV: Contact Audio Spectrogram Subspace  (AST vs. Whisper vs. 2D Vision)", fontsize=14, fontweight="bold", y=0.975, color="#0f172a")

    ax_m = fig.add_subplot(gs[0:2, 0]); ax_m.imshow(aud_mels[best_ep_idx], origin="lower", aspect="auto", cmap="magma")
    ax_m.set_title(f"Input Causal Log-Mel (64×{L_aud})\nEp {best_ep_idx:02d} · Full Grasp-to-Place", fontsize=10, fontweight="bold"); ax_m.set_ylabel("Mel Bin", fontsize=9)
    ax_f = fig.add_subplot(gs[2:4, 0]); ts = np.arange(L_aud) / 30.0
    ax_f.plot(ts, aud_forces[best_ep_idx], color="#ea580c", lw=1.8); ax_ft = ax_f.twinx()
    ax_ft.plot(ts, aud_mels[best_ep_idx, 32:, :].mean(axis=0), color="#2563eb", lw=1.2, alpha=0.85)
    ax_f.set_title("Synchronized Jaw Force & HF Mel", fontsize=9.5, fontweight="bold"); ax_f.set_xlabel("Time [s]", fontsize=9)
    ax_f.set_ylabel("|F| [N]", color="#ea580c", fontsize=8.5); ax_ft.set_ylabel("HF Mel", color="#2563eb", fontsize=8.5); ax_f.grid(True, alpha=0.25)

    aud_rows = [
        ("AST (AudioSet Acoustic ViT)", aud_ast_ep),
        ("Whisper-Base (Speech 1D Enc)", aud_wh_ep),
        ("DINOv3 (2D Vision on Mel)", aud_dino_ep),
        ("SigLIP2 (2D VLM on Mel)", aud_sig_ep),
    ]
    for r_i, (label, toks) in enumerate(aud_rows):
        E, Fg, Tg, D = toks.shape
        X_all = torch.from_numpy(toks.reshape(-1, D)).to(DEVICE)
        mv, V, sv, er, _ = eig_svd(X_all)
        mel_g = F.interpolate(torch.from_numpy(aud_mels).unsqueeze(1).to(DEVICE, dtype=torch.float32), size=(Fg, Tg), mode="area").permute(0, 2, 3, 1).reshape(-1, 1)
        spec_r2 = ridge_r2((X_all - mv) @ V[:, :32], mel_g, train_ep_cut * Fg * Tg, lam=5.0)
        tf_c = torch.from_numpy(toks).to(DEVICE) - mv.view(1, 1, 1, D)
        t_256 = F.interpolate((tf_c.mean(dim=1) @ V[:, :24]).permute(0, 2, 1), size=L_aud, mode="linear", align_corners=False).permute(0, 2, 1)
        hf_gt = torch.from_numpy(aud_mels[:, 32:, :].mean(axis=1).reshape(-1, 1)).to(DEVICE, dtype=torch.float32)
        hf_r2 = ridge_r2(t_256.reshape(-1, 24), hf_gt, train_ep_cut * L_aud, lam=5.0)
        summary_part1["audio"][label] = {"grid": [Fg, Tg], "dim": D, "eff_rank": er, "spec_r2": spec_r2, "hf_r2": hf_r2, "svals": sv[:32].tolist()}
        proj = (tf_c[best_ep_idx] @ V[:, :5]).cpu().numpy()
        tcol = "#0f766e" if r_i == 0 else ("#b45309" if r_i == 1 else "#b91c1c")
        for c_i in range(5):
            ax = fig.add_subplot(gs[r_i, c_i + 2])
            g2 = proj[:, :, c_i]; vm = np.percentile(np.abs(g2), 97) + 1e-6
            ax.imshow(g2, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1"); sp.set_linewidth(0.8)
            if c_i == 2:
                ax.set_title(f"{label} ({Fg}×{Tg})  [Spec R²={spec_r2:.2f} | HF Impact R²={hf_r2:.2f}]", fontsize=9.8, fontweight="bold", pad=5, color=tcol)
            if r_i == 3:
                ax.set_xlabel(f"⟨x − x̄, v_{c_i+1}⟩ (Time →)", fontsize=9.5, labelpad=4)

    gs_ra = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 8], hspace=0.42)
    ax_ba = fig.add_subplot(gs_ra[0])
    sa_names = ["AST (Audio)", "Whisper (1D)", "DINOv3 (2D)", "SigLIP2 (VLM)"]
    ya = np.arange(4)
    ax_ba.barh(ya - 0.17, [max(0, summary_part1["audio"][r[0]]["spec_r2"]) for r in aud_rows], height=0.32, color="#0ea5e9", label="2D Spec R²")
    ax_ba.barh(ya + 0.17, [max(0, summary_part1["audio"][r[0]]["hf_r2"]) for r in aud_rows], height=0.32, color="#f97316", label="HF Impact R²")
    ax_ba.set_yticks(ya); ax_ba.set_yticklabels(sa_names, fontsize=8.8); ax_ba.invert_yaxis(); ax_ba.set_xlim(0, 1.04)
    ax_ba.set_xlabel("Held-out Acoustic Probe R²", fontsize=9); ax_ba.set_title("Acoustic Contact Fidelity", fontsize=10, fontweight="bold")
    ax_ba.grid(axis="x", alpha=0.3); ax_ba.legend(loc="lower right", fontsize=7.8)

    ax_sa = fig.add_subplot(gs_ra[1])
    ca = ["#0d9488", "#d97706", "#dc2626", "#9333ea"]
    for idx_l, (label, _) in enumerate(aud_rows):
        sv = np.array(summary_part1["audio"][label]["svals"]); sv = sv / sv[0]
        ax_sa.plot(np.arange(1, len(sv) + 1), sv, "-" if idx_l == 0 else "--", lw=1.8, color=ca[idx_l], label=sa_names[idx_l])
    ax_sa.set_yscale("log"); ax_sa.set_xlabel("Singular Index k", fontsize=9); ax_sa.set_ylabel("σ_k / σ_1", fontsize=9)
    ax_sa.set_title("Spectrogram Singular Spectrum", fontsize=10, fontweight="bold"); ax_sa.grid(True, alpha=0.3); ax_sa.legend(fontsize=7.5)
    fig.savefig(args.out / "fig4_contact_audio_svd.png", bbox_inches="tight", dpi=260)
    plt.close(fig)

    (args.out / "summary_part1_single_modality.json").write_text(json.dumps(summary_part1, indent=2))
    print("PART1_SINGLE_MODALITY_COMPLETE")


if __name__ == "__main__":
    main()
