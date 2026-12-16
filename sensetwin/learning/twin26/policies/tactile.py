"""Tactile history and reactive diffusion policies."""

from __future__ import annotations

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
    MultimodalTokenConditioner,
    ValidatedConvStem,
    _canonical_camera_list,
    _masked_mse,
)
from sensetwin.learning.twin26.policies.denoising import (
    _CosineDDIMSchedule,
    _HorizonConvUNet1D,
    _HorizonViTDenoiser,
)


class Twin26RDPPolicy(nn.Module):
    """Reactive Diffusion Policy (`rdp_joint8`): Asymmetric Tactile-Conditioned Continuous/VQ VAE + Latent Diffusion (`H=8, E=4`).

    Matches official `third_party/reactive_diffusion_policy` `at_peel.yaml` (`use_vq=False` continuous KL-VAE default,
    with `use_vq=True` vector-quantized option).
    """

    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        action_layout: ActionLayout,
        hidden_dim: int = 256,
        latent_tokens: int = 4,
        latent_dim: int = 16,
        use_vq: bool = False,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.latent_tokens = int(latent_tokens)
        self.latent_dim = int(latent_dim)
        self.use_vq = bool(use_vq)
        self.action_layout = action_layout

        self.cond = MultimodalTokenConditioner(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            modalities=("rgb", "tactile"),
            state_mean=state_mean,
            state_std=state_std,
        )
        self.fast_tac_stem = ValidatedConvStem(3, hidden_dim // 2, label="RDP.fast_tactile")
        self.fast_pad_embed = nn.Parameter(torch.randn(1, 4, hidden_dim // 2) * 0.02)
        self.fast_tac_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
        )

        # Stage-1 Asymmetric Action-Tactile Tokenizer: q(z | a_{0:8}, tac) & p(a_{0:8} | z, tac_fast)
        enc_out = latent_tokens * latent_dim * (1 if use_vq else 2)
        self.ae_encoder = nn.Sequential(
            nn.Linear(self.chunk_size * action_dim + hidden_dim // 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, enc_out),
        )
        if use_vq:
            self.codebook = nn.Embedding(256, latent_dim)
            nn.init.uniform_(self.codebook.weight, -1.0 / 256, 1.0 / 256)
        self.ae_decoder = nn.Sequential(
            nn.Linear(latent_tokens * latent_dim + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.chunk_size * action_dim),
        )

        # Stage-2 Latent Diffusion over z: (B, latent_tokens, latent_dim)
        self.schedule = _CosineDDIMSchedule(train_steps=100, infer_steps=10)
        self.latent_denoiser = _HorizonConvUNet1D(latent_dim, hidden_dim, width=96)
        self.training_stage: str = "stage1_ae"

    def set_training_stage(self, stage: str) -> None:
        """Switches RDP between Stage-1 Asymmetric Tokenizer training and Stage-2 Frozen-AE Latent Diffusion."""
        if stage not in ("stage1_ae", "stage2_ldm"):
            raise ValueError(f"RDP stage must be 'stage1_ae' or 'stage2_ldm'; got {stage!r}")
        self.training_stage = stage
        ae_trainable = stage == "stage1_ae"
        self.ae_encoder.requires_grad_(ae_trainable)
        self.ae_decoder.requires_grad_(ae_trainable)
        self.fast_tac_stem.requires_grad_(ae_trainable)
        self.fast_pad_embed.requires_grad_(ae_trainable)
        self.fast_tac_proj.requires_grad_(ae_trainable)
        if self.use_vq:
            self.codebook.requires_grad_(ae_trainable)

    def _fast_tactile_feat(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        tac = batch["tactile"]
        B, P = int(tac.shape[0]), int(tac.shape[1])
        pads = self.fast_tac_stem(tac.reshape(B * P, *tac.shape[2:])).reshape(B, P, -1) + self.fast_pad_embed[:, :P, :]
        pad_mean = pads.mean(dim=1)
        pad_diff = (pads[:, 0] - pads[:, 1]) if P >= 2 else torch.zeros_like(pad_mean)
        return self.fast_tac_proj(torch.cat([pad_mean, pad_diff], dim=-1))

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        target_norm = self.action_layout.normalize_torch(batch["actions"])
        B = int(target_norm.shape[0])

        if self.training_stage == "stage1_ae":
            fast_tac = self._fast_tactile_feat(batch)
            enc_raw = self.ae_encoder(torch.cat([target_norm.reshape(B, -1), fast_tac], dim=-1))
            if self.use_vq:
                z_e = enc_raw.reshape(B, self.latent_tokens, self.latent_dim)
                dists = torch.cdist(z_e.reshape(-1, self.latent_dim), self.codebook.weight)
                idx = dists.argmin(dim=-1)
                z_q = self.codebook(idx).reshape(B, self.latent_tokens, self.latent_dim)
                reg_loss = F.mse_loss(z_q.detach(), z_e) * 0.25 + F.mse_loss(z_q, z_e.detach())
                z = z_e + (z_q - z_e).detach()
            else:
                mu, logvar = enc_raw.chunk(2, dim=-1)
                logvar = logvar.clamp(-8.0, 8.0)
                z_flat = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
                z = z_flat.reshape(B, self.latent_tokens, self.latent_dim)
                reg_loss = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean() * 0.01

            rec_norm = self.ae_decoder(torch.cat([z.reshape(B, -1), fast_tac], dim=-1)).reshape(
                B, self.chunk_size, self.action_dim
            )
            rec_loss = _masked_mse(rec_norm, target_norm, batch["is_pad"], self.action_layout)
            total = rec_loss + reg_loss
            return {"loss": total, "rec_loss": rec_loss.detach(), "ldm_loss": torch.zeros_like(rec_loss.detach())}

        # Stage 2: Asymmetric tokenizer is frozen; sample latent z target under no_grad and fit latent diffusion
        with torch.no_grad():
            fast_tac = self._fast_tactile_feat(batch)
            enc_raw = self.ae_encoder(torch.cat([target_norm.reshape(B, -1), fast_tac], dim=-1))
            if self.use_vq:
                z_e = enc_raw.reshape(B, self.latent_tokens, self.latent_dim)
                idx = torch.cdist(z_e.reshape(-1, self.latent_dim), self.codebook.weight).argmin(dim=-1)
                z_target = self.codebook(idx).reshape(B, self.latent_tokens, self.latent_dim)
            else:
                mu, _ = enc_raw.chunk(2, dim=-1)
                z_target = mu.reshape(B, self.latent_tokens, self.latent_dim)

        _, slow_cond = self.cond(batch)
        noise = torch.randn_like(z_target)
        t_idx = torch.randint(0, self.schedule.train_steps, (B,), device=z_target.device, dtype=torch.long)
        zt = self.schedule.add_noise(z_target, noise, t_idx)
        pred_eps = self.latent_denoiser(zt, t_idx.to(z_target.dtype) / float(self.schedule.train_steps), slow_cond)
        ldm_loss = F.mse_loss(pred_eps, noise)
        return {"loss": ldm_loss, "rec_loss": torch.zeros_like(ldm_loss.detach()), "ldm_loss": ldm_loss.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            _, slow_cond = self.cond(batch)
            fast_tac = self._fast_tactile_feat(batch)
            B = int(slow_cond.shape[0])
            z_pred = self.schedule.ddim_sample(
                lambda z, t_norm: self.latent_denoiser(z, t_norm, slow_cond),
                (B, self.latent_tokens, self.latent_dim),
                device=slow_cond.device,
                dtype=slow_cond.dtype,
                sample_seed=sample_seed,
            )
            act_norm = self.ae_decoder(torch.cat([z_pred.reshape(B, -1), fast_tac], dim=-1)).reshape(
                B, self.chunk_size, self.action_dim
            )
            return self.action_layout.denormalize_torch(act_norm, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)


class Twin26TempTac4FMPolicy(nn.Module):
    """4-Frame (`[-3, -2, -1, 0]` @ 30 Hz) Temporal Visuo-Tactile Flow-Matching Policy (`temp_tac4_fm`)."""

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

        self.state_mlp = nn.Sequential(nn.Linear(state_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.rgb_stem = ValidatedConvStem(3, hidden_dim, label="TempTac4FM.rgb")
        self.cam_view_embed = nn.Embedding(5, hidden_dim)
        self.tac_stem = ValidatedConvStem(3, hidden_dim, label="TempTac4FM.tactile")
        self.temp_pos = nn.Parameter(torch.randn(1, 4, 1, hidden_dim) * 0.02)
        self.pad_id_embed = nn.Parameter(torch.randn(1, 1, 4, hidden_dim) * 0.02)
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
        B_cam, V = int(frames[0].shape[0]), len(frames)
        rgb_feats = self.rgb_stem(torch.stack(frames, dim=1).reshape(B_cam * V, *frames[0].shape[1:])).reshape(
            B_cam, V, -1
        )
        slot_ids = torch.tensor([_CAM_SLOT_MAP.get(k, 4) for k in cam_names], device=rgb_feats.device, dtype=torch.long)
        rgb_toks = rgb_feats + self.cam_view_embed(slot_ids).unsqueeze(0)

        tac4 = batch["tactile_hist4"]  # (B, 4, P, 3, H, W)
        B, T4, P = int(tac4.shape[0]), int(tac4.shape[1]), int(tac4.shape[2])
        flat = tac4.reshape(B * T4 * P, *tac4.shape[3:])
        tac_tok = (
            self.tac_stem(flat).reshape(B, T4, P, -1)
            + self.temp_pos[:, :T4, :, :]
            + self.pad_id_embed[:, :, :P, :]
        ).reshape(B, T4 * P, -1)
        return torch.cat([st, rgb_toks, tac_tok], dim=1)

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
