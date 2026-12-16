"""Point-cloud policy architectures."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    ActionLayout,
)
from sensetwin.learning.twin26.policies.common import (
    _CAM_SLOT_MAP,
    ValidatedConvStem,
    _canonical_camera_list,
    _masked_mse,
)
from sensetwin.learning.twin26.policies.denoising import (
    _CosineDDIMSchedule,
    _HorizonConvUNet1D,
    _HorizonViTDenoiser,
)
from sensetwin.learning.twin26.pretrained_encoders import (
    get_cached_resnet18_state_dict,
)


class MultiStagePointNetEncoder(nn.Module):
    """Faithful port of `Improved-3D-Diffusion-Policy` stage-wise local + global-max concatenation PointNet."""

    def __init__(self, in_channels: int = 6, out_channels: int = 256) -> None:
        super().__init__()
        dims = (64, 128, 256)
        self.stage0 = nn.Sequential(nn.Linear(in_channels, dims[0]), nn.LayerNorm(dims[0]), nn.ReLU())
        self.stage1 = nn.Sequential(nn.Linear(dims[0] * 2, dims[1]), nn.LayerNorm(dims[1]), nn.ReLU())
        self.stage2 = nn.Sequential(nn.Linear(dims[1] * 2, dims[2]), nn.LayerNorm(dims[2]), nn.ReLU())
        self.final_proj = nn.Sequential(nn.Linear(dims[2], out_channels), nn.LayerNorm(out_channels), nn.SiLU())
        sd, src_tag = get_cached_resnet18_state_dict()
        if int(in_channels) >= 6:
            with torch.no_grad():
                self.stage0[0].weight[:, 3:6].copy_(sd["conv1.weight"][:, :, 3, 3])
        self.pretrained_source = f"{src_tag}_idp3_rgb_point_transfer"

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        # pts: (B, N, C)
        valid = pts[..., :3].norm(dim=-1, keepdim=True) > 1e-5
        has_any = valid.any(dim=1, keepdim=True)
        safe_valid = torch.where(has_any, valid, torch.ones_like(valid))
        h0 = self.stage0(pts)
        g0 = h0.masked_fill(~safe_valid, -1e9).amax(dim=1, keepdim=True)
        g0 = torch.where(has_any, g0, torch.zeros_like(g0)).expand_as(h0)
        h1 = self.stage1(torch.cat([h0, g0], dim=-1))
        g1 = h1.masked_fill(~safe_valid, -1e9).amax(dim=1, keepdim=True)
        g1 = torch.where(has_any, g1, torch.zeros_like(g1)).expand_as(h1)
        h2 = self.stage2(torch.cat([h1, g1], dim=-1))
        g2 = h2.masked_fill(~safe_valid, -1e9).amax(dim=1)
        g2 = torch.where(has_any.squeeze(1), g2, torch.zeros_like(g2))
        return self.final_proj(g2)


class Twin26iDP3Policy(nn.Module):
    """Improved 3D Diffusion Policy (`idp3`): egocentric `To=2`, `MultiStagePointNetEncoder`, internal `H=16` sliced `[1:9]`."""

    INTERNAL_HORIZON = 16
    N_OBS_STEPS = 2

    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        action_layout: ActionLayout,
        hidden_dim: int = 256,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        if chunk_size != CANONICAL_CHUNK_SIZE:
            raise ValueError(f"Twin26iDP3Policy requires external chunk_size=8, got {chunk_size}")
        self.chunk_size = CANONICAL_CHUNK_SIZE
        self.action_dim = int(action_dim)
        self.action_layout = action_layout
        s_mean = torch.zeros(state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        self.pc_encoder = MultiStagePointNetEncoder(in_channels=6, out_channels=hidden_dim)
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.SiLU())
        cond_in = self.N_OBS_STEPS * (hidden_dim + hidden_dim // 2)
        self.cond_fuse = nn.Sequential(nn.Linear(cond_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.schedule = _CosineDDIMSchedule(train_steps=100, infer_steps=10)
        self.denoiser = _HorizonConvUNet1D(action_dim, hidden_dim, width=128)

    def _encode(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        st2 = (batch["state_hist2"] - self.state_mean) / self.state_std  # (B, 2, D_s)
        pc2 = batch["pointcloud_ego_hist2"]  # (B, 2, N, 6)
        if pc2.shape[-1] < 6:
            pc2 = F.pad(pc2, (0, 6 - pc2.shape[-1]))
        B, To = int(st2.shape[0]), int(st2.shape[1])
        pc_feat = self.pc_encoder(pc2[..., :6].reshape(B * To, pc2.shape[2], 6)).reshape(B, To, -1)
        st_feat = self.state_mlp(st2)
        return self.cond_fuse(torch.cat([pc_feat, st_feat], dim=-1).reshape(B, -1))

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cond = self._encode(batch)
        active_16 = batch["h16_active_mask"]  # (B, 16), True strictly inside [1:9]
        # Zero out inactive steps BEFORE adding noise so 1D convolutions never see future labels t+8..t+14!
        x0_16 = self.action_layout.normalize_torch(batch["actions_h16"]) * active_16.unsqueeze(-1).to(cond.dtype)
        B = int(x0_16.shape[0])
        noise = torch.randn_like(x0_16)
        t_idx = torch.randint(0, self.schedule.train_steps, (B,), device=x0_16.device, dtype=torch.long)
        xt = self.schedule.add_noise(x0_16, noise, t_idx)
        pred_eps = self.denoiser(xt, t_idx.to(x0_16.dtype) / float(self.schedule.train_steps), cond)
        # Zero loss outside [To-1 : To-1+8] == [1:9] -> zero future label leakage!
        mse = _masked_mse(pred_eps, noise, ~active_16, self.action_layout)
        return {"loss": mse, "mse": mse.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            cond = self._encode(batch)
            B = int(cond.shape[0])
            pred_16 = self.schedule.ddim_sample(
                lambda x, t_norm: self.denoiser(x, t_norm, cond),
                (B, self.INTERNAL_HORIZON, self.action_dim),
                device=cond.device,
                dtype=cond.dtype,
                sample_seed=sample_seed,
            )
            start = self.N_OBS_STEPS - 1  # 1
            pred_8 = pred_16[:, start : start + self.chunk_size]  # [1:9] -> (B, 8, A)
            return self.action_layout.denormalize_torch(pred_8, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)


class Lift3dPointPatchBackbone(nn.Module):
    """Pure-PyTorch Lift3D point-patch ViT-B/32 encoder removing the dead `pytorch3d` FPS call in `LIFT3D/networks.py:76`."""

    def __init__(self, num_groups: int = 64, group_size: int = 16, embed_dim: int = 256, num_layers: int = 4) -> None:
        super().__init__()
        self.num_groups = int(num_groups)
        self.group_size = int(group_size)
        self.embed_dim = int(embed_dim)
        self.patch_mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, embed_dim),
        )
        self.center_pos = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=8,
            dim_feedforward=embed_dim * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)
        sd, src_tag = get_cached_resnet18_state_dict()
        with torch.no_grad():
            self.patch_mlp[0].weight[:, 3:6].copy_(sd["conv1.weight"][:, :, 3, 3])
        self.pretrained_source = f"{src_tag}_lift3d_rgb_patch_transfer"
        self.official_lift3d_loaded: bool = False
        env_ckpt = os.environ.get("SENSETWIN_PRETRAINED_LIFT3D_CKPT", "").strip()
        if env_ckpt:
            self.load_official_lift3d_checkpoint(env_ckpt)

    def _sample_centers_pure_torch(self, xyz: torch.Tensor) -> torch.Tensor:
        # Deterministic strided selection during eval / uniform subset during train (matches LIFT3D's torch.randint behavior without pytorch3d)
        B, N, _ = xyz.shape
        G = min(self.num_groups, N)
        if self.training:
            idx = torch.randint(0, N, (B, G), device=xyz.device)
        else:
            lin = torch.linspace(0, N - 1, G, device=xyz.device).long()
            idx = lin.unsqueeze(0).expand(B, -1)
        return torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

    def forward(self, pts_xyzrgb: torch.Tensor) -> torch.Tensor:
        if pts_xyzrgb.shape[-1] < 6:
            pts_xyzrgb = F.pad(pts_xyzrgb, (0, 6 - pts_xyzrgb.shape[-1]))
        xyz = pts_xyzrgb[..., :3]
        rgb = pts_xyzrgb[..., 3:6]
        centers = self._sample_centers_pure_torch(xyz)  # (B, G, 3)
        dists = torch.cdist(centers, xyz)  # (B, G, N)
        k = min(self.group_size, xyz.shape[1])
        knn_idx = dists.topk(k, dim=-1, largest=False).indices  # (B, G, K)
        B, G = centers.shape[:2]
        flat_idx = knn_idx.reshape(B, G * k, 1)
        nbr_xyz = torch.gather(xyz, 1, flat_idx.expand(-1, -1, 3)).reshape(B, G, k, 3) - centers.unsqueeze(2)
        nbr_rgb = torch.gather(rgb, 1, flat_idx.expand(-1, -1, 3)).reshape(B, G, k, 3)
        patches = self.patch_mlp(torch.cat([nbr_xyz, nbr_rgb], dim=-1)).amax(dim=2)  # (B, G, D)
        tokens = patches + self.center_pos(centers)
        cls = self.cls_token.expand(B, -1, -1)
        out = self.norm(self.blocks(torch.cat([cls, tokens], dim=1)))
        return out

    def load_official_lift3d_checkpoint(self, ckpt_path: str | Path) -> dict[str, int]:
        """Loads compatible tensor keys from `lift3d_clip_base.pth` (`third_party/LIFT3D`), refusing 0-match silent bypass."""
        path = Path(ckpt_path)
        if not path.is_file():
            raise FileNotFoundError(f"Lift3D pretrained checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        src = payload.get("state_dict", payload.get("model_state_dict", payload.get("model", payload)))
        if not isinstance(src, dict):
            raise RuntimeError(f"Lift3D checkpoint {path} does not contain a state_dict mapping")
        own = self.state_dict()
        matched: dict[str, torch.Tensor] = {}
        for raw_k, val in src.items():
            if not isinstance(val, torch.Tensor):
                continue
            for cand in (
                raw_k,
                raw_k.removeprefix("module."),
                raw_k.removeprefix("backbone."),
                raw_k.removeprefix("point_encoder."),
                raw_k.removeprefix("lift3d."),
            ):
                if cand in own and tuple(val.shape) == tuple(own[cand].shape):
                    matched[cand] = val
                    break
        if not matched:
            raise RuntimeError(
                f"Lift3D checkpoint {path} matched 0/{len(own)} tensors in Lift3dPointPatchBackbone "
                "(refusing silent random initialization)!"
            )
        self.load_state_dict(matched, strict=False)
        self.official_lift3d_loaded = True
        self.pretrained_source = f"lift3d_ckpt:{path.name}({len(matched)}/{len(own)})"
        return {"matched_tensors": len(matched), "total_target_tensors": len(own)}


class Twin26Lift3DFMPolicy(nn.Module):
    """3D Foundation Backbone + 8-step Flow-Matching Joint Policy (`lift3d_fm`, `>=224x224` Multi-View RGB + Point-Patch ViT)."""

    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        action_layout: ActionLayout,
        hidden_dim: int = 256,
        ode_steps: int = 10,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.ode_steps = int(ode_steps)
        self.action_layout = action_layout
        s_mean = torch.zeros(state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        self.lift3d = Lift3dPointPatchBackbone(embed_dim=hidden_dim)
        self.rgb_stem = ValidatedConvStem(3, hidden_dim, label="Lift3DFM.rgb")
        self.cam_view_embed = nn.Embedding(5, hidden_dim)
        self.state_mlp = nn.Sequential(nn.Linear(state_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.velocity = _HorizonViTDenoiser(action_dim, self.chunk_size, hidden_dim, width=hidden_dim)

    def _tokens(self, batch: Mapping[str, Any]) -> torch.Tensor:
        st_cur = (batch["state"] - self.state_mean) / self.state_std
        st_vel = (
            ((batch["state_hist2"][:, 1] - batch["state_hist2"][:, 0]) / self.state_std)
            if "state_hist2" in batch
            else torch.zeros_like(st_cur)
        )
        st = self.state_mlp(torch.cat([st_cur, st_vel], dim=-1)).unsqueeze(1)
        cam_names, frames = _canonical_camera_list(batch)
        B, V = int(frames[0].shape[0]), len(frames)
        rgb_feats = self.rgb_stem(torch.stack(frames, dim=1).reshape(B * V, *frames[0].shape[1:])).reshape(B, V, -1)
        slot_ids = torch.tensor([_CAM_SLOT_MAP.get(k, 4) for k in cam_names], device=rgb_feats.device, dtype=torch.long)
        rgb_toks = rgb_feats + self.cam_view_embed(slot_ids).unsqueeze(0)
        pc_toks = self.lift3d(batch["pointcloud"])
        return torch.cat([st, rgb_toks, pc_toks], dim=1)

    def compute_loss(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        mem = self._tokens(batch)
        x1 = self.action_layout.normalize_torch(batch["actions"])
        x0 = torch.randn_like(x1)
        B = int(x1.shape[0])
        tau = torch.rand((B,), device=x1.device, dtype=x1.dtype)
        xt = (1.0 - 0.9999 * tau.view(B, 1, 1)) * x0 + tau.view(B, 1, 1) * x1
        pred_v = self.velocity(xt, tau, mem)
        loss = _masked_mse(pred_v, x1 - 0.9999 * x0, batch["is_pad"], self.action_layout, raw_actions=batch["actions"])
        return {"loss": loss, "fm_loss": loss.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            mem = self._tokens(batch)
            B = int(mem.shape[0])
            gen = torch.Generator(device=str(mem.device))
            gen.manual_seed(int(sample_seed))
            x = torch.randn((B, self.chunk_size, self.action_dim), generator=gen, device=mem.device, dtype=mem.dtype)
            dt = 1.0 / float(self.ode_steps)
            for i in range(self.ode_steps):
                t0 = torch.full((B,), i * dt, device=mem.device, dtype=mem.dtype)
                tm = torch.full((B,), (i + 0.5) * dt, device=mem.device, dtype=mem.dtype)
                k1 = self.velocity(x, t0, mem)
                k2 = self.velocity(x + 0.5 * dt * k1, tm, mem)
                x = x + dt * k2
            return self.action_layout.denormalize_torch(x, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)
