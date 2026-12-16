"""ACT, diffusion, flow and dual-rate heads with public specialist imports."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from sensetwin.learning.twin26.contracts import (
    CANONICAL_CHUNK_SIZE,
    ActionLayout,
)
from sensetwin.learning.twin26.policies.audio import (
    Twin26ManiWAVPolicy as Twin26ManiWAVPolicy,
    Twin26PlayItByEarPolicy as Twin26PlayItByEarPolicy,
)
from sensetwin.learning.twin26.policies.common import (
    MultimodalTokenConditioner as MultimodalTokenConditioner,
    ValidatedConvStem as ValidatedConvStem,
    _masked_l1,
    _masked_mse,
)
from sensetwin.learning.twin26.policies.denoising import (
    _CosineDDIMSchedule,
    _HorizonConvUNet1D,
    _HorizonViTDenoiser,
)
from sensetwin.learning.twin26.policies.geometry import (
    Lift3dPointPatchBackbone as Lift3dPointPatchBackbone,
    MultiStagePointNetEncoder as MultiStagePointNetEncoder,
    Twin26iDP3Policy as Twin26iDP3Policy,
    Twin26Lift3DFMPolicy as Twin26Lift3DFMPolicy,
)
from sensetwin.learning.twin26.policies.tactile import (
    Twin26RDPPolicy as Twin26RDPPolicy,
    Twin26TempTac4FMPolicy as Twin26TempTac4FMPolicy,
)


class Twin26ACTPolicy(nn.Module):
    """CVAE Action Chunking Transformer (`chunk_size=8`, `>=224x224`) supporting `act`, `vt_act`, `full_act`."""

    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        action_layout: ActionLayout,
        modalities: Sequence[str] = ("rgb",),
        hidden_dim: int = 256,
        latent_dim: int = 32,
        kl_weight: float = 10.0,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.kl_weight = float(kl_weight)
        self.action_layout = action_layout

        self.cond = MultimodalTokenConditioner(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            modalities=modalities,
            state_mean=state_mean,
            state_std=state_std,
        )
        # CVAE posterior q(z | o, a_{0:8})
        self.cvae_enc = nn.Sequential(
            nn.Linear(hidden_dim + self.chunk_size * action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        self.z_proj = nn.Linear(latent_dim, hidden_dim)
        self.query_embed = nn.Parameter(torch.randn(1, self.chunk_size, hidden_dim) * 0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=4,
            dim_feedforward=hidden_dim * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=3)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, action_dim))

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        seq, pooled = self.cond(batch)
        target_norm = self.action_layout.normalize_torch(batch["actions"])
        B = int(target_norm.shape[0])
        mu, logvar = self.cvae_enc(torch.cat([pooled, target_norm.reshape(B, -1)], dim=-1)).chunk(2, dim=-1)
        logvar = logvar.clamp(-10.0, 10.0)
        z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
        if self.training:
            # Drop posterior z to deployment prior z=0 on 15% of samples to eliminate posterior-prior mismatch at eval
            prior_mask = (torch.rand((B, 1), device=z.device) >= 0.15).to(z.dtype)
            z = z * prior_mask
        z_tok = self.z_proj(z).unsqueeze(1)
        mem = torch.cat([seq, z_tok], dim=1)
        pred_norm = self.head(self.decoder(self.query_embed.expand(B, -1, -1), mem))

        l1 = _masked_l1(pred_norm, target_norm, batch["is_pad"], self.action_layout, raw_actions=batch["actions"])
        kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
        loss = l1 + self.kl_weight * kl * 0.01
        return {"loss": loss, "l1": l1.detach(), "kl": kl.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        del sample_seed
        was_training = self.training
        self.eval()
        try:
            seq, _ = self.cond(batch)
            B = int(seq.shape[0])
            z_zero = torch.zeros((B, self.latent_dim), device=seq.device, dtype=seq.dtype)
            mem = torch.cat([seq, self.z_proj(z_zero).unsqueeze(1)], dim=1)
            pred_norm = self.head(self.decoder(self.query_embed.expand(B, -1, -1), mem))
            return self.action_layout.denormalize_torch(pred_norm, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)


class Twin26DiffusionPolicy(nn.Module):
    """DDIM Diffusion Policy (`H=8`) supporting `dp_unet`, `dp_vit`, `vt_dp`, `full_dp`, and `dp3`."""

    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        action_layout: ActionLayout,
        modalities: Sequence[str] = ("rgb",),
        denoiser_type: str = "unet",
        hidden_dim: int = 256,
        chunk_size: int = CANONICAL_CHUNK_SIZE,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.denoiser_type = denoiser_type
        self.action_layout = action_layout
        self.cond = MultimodalTokenConditioner(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            modalities=modalities,
            state_mean=state_mean,
            state_std=state_std,
        )
        self.schedule = _CosineDDIMSchedule(train_steps=100, infer_steps=10)
        if denoiser_type == "vit":
            self.denoiser: nn.Module = _HorizonViTDenoiser(action_dim, self.chunk_size, hidden_dim, width=hidden_dim)
        else:
            self.denoiser = _HorizonConvUNet1D(action_dim, hidden_dim, width=128)

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        seq, pooled = self.cond(batch)
        x0 = self.action_layout.normalize_torch(batch["actions"])
        B = int(x0.shape[0])
        noise = torch.randn_like(x0)
        t_idx = torch.randint(0, self.schedule.train_steps, (B,), device=x0.device, dtype=torch.long)
        xt = self.schedule.add_noise(x0, noise, t_idx)
        t_norm = t_idx.to(x0.dtype) / float(self.schedule.train_steps)
        c_in = seq if self.denoiser_type == "vit" else pooled
        pred_eps = self.denoiser(xt, t_norm, c_in)
        mse = _masked_mse(pred_eps, noise, batch["is_pad"], self.action_layout, raw_actions=batch["actions"])
        return {"loss": mse, "mse": mse.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            seq, pooled = self.cond(batch)
            B = int(pooled.shape[0])
            c_in = seq if self.denoiser_type == "vit" else pooled
            norm_pred = self.schedule.ddim_sample(
                lambda x, t_norm: self.denoiser(x, t_norm, c_in),
                (B, self.chunk_size, self.action_dim),
                device=pooled.device,
                dtype=pooled.dtype,
                sample_seed=sample_seed,
            )
            return self.action_layout.denormalize_torch(norm_pred, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)


class Twin26FlowMatchingPolicy(nn.Module):
    """Conditional Flow-Matching ODE Policy (`H=8`, `midpoint` 10 steps) for `scratch_fm`, `point_fm`, `full_fm`."""

    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        action_layout: ActionLayout,
        modalities: Sequence[str] = ("rgb",),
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
        self.cond = MultimodalTokenConditioner(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            modalities=modalities,
            state_mean=state_mean,
            state_std=state_std,
        )
        self.velocity = _HorizonViTDenoiser(action_dim, self.chunk_size, hidden_dim, width=hidden_dim)

    def _encode_tokens(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        seq, _ = self.cond(batch)
        return seq

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        seq = self._encode_tokens(batch)
        x1 = self.action_layout.normalize_torch(batch["actions"])
        x0 = torch.randn_like(x1)
        B = int(x1.shape[0])
        tau = torch.rand((B,), device=x1.device, dtype=x1.dtype)
        tau_b = tau.view(B, 1, 1)
        xt = (1.0 - 0.9999 * tau_b) * x0 + tau_b * x1
        target_v = x1 - 0.9999 * x0
        pred_v = self.velocity(xt, tau, seq)
        loss = _masked_mse(pred_v, target_v, batch["is_pad"], self.action_layout, raw_actions=batch["actions"])
        return {"loss": loss, "fm_loss": loss.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            seq = self._encode_tokens(batch)
            B = int(seq.shape[0])
            gen = torch.Generator(device=str(seq.device))
            gen.manual_seed(int(sample_seed))
            x = torch.randn((B, self.chunk_size, self.action_dim), generator=gen, device=seq.device, dtype=seq.dtype)
            dt = 1.0 / float(self.ode_steps)
            for i in range(self.ode_steps):
                t0 = torch.full((B,), i * dt, device=seq.device, dtype=seq.dtype)
                tm = torch.full((B,), (i + 0.5) * dt, device=seq.device, dtype=seq.dtype)
                k1 = self.velocity(x, t0, seq)
                k2 = self.velocity(x + 0.5 * dt * k1, tm, seq)
                x = x + dt * k2
            return self.action_layout.denormalize_torch(x, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)


class Twin26DualRateWAMPolicy(Twin26FlowMatchingPolicy):
    """Multi-rate slow-visual / fast-multisensory Flamingo-gated Flow-Matching WAM baseline (`vla_wam`)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(modalities=("rgb", "pointcloud", "tactile", "audio"), **kwargs)
        d = self.cond.hidden_dim
        self.slow_gate = nn.Parameter(torch.zeros(1))
        self.slow_proj = nn.Linear(d, d)

    def _encode_tokens(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        seq, _ = self.cond(batch)
        slow = seq[:, 1:2] + torch.tanh(self.slow_gate) * self.slow_proj(seq[:, 1:2])
        return torch.cat([seq[:, :1], slow, seq[:, 2:]], dim=1)
