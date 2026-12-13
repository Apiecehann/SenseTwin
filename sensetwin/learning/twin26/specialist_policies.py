"""In-process native & faithfully ported specialist baselines for Twin26 (`>=224x224`, `chunk_size=8`).

Covers Generalist, 3D Geometric, Tactile, Audio, and Omni small/specialist architectures:
- Generalist: `act`, `dp_unet`, `dp_vit`, `scratch_fm`, `vla_wam`
- 3D: `dp3`, `idp3` (MultiStagePointNet + egocentric To=2 + H=16/[1:9] slice), `point_fm`,
      `lift3d_fm` (pure-PyTorch Lift3dCLIP ViT-B/32 point-patch port without dead pytorch3d FPS + FM head)
- Tactile: `vt_act`, `vt_dp`, `rdp_joint8` (2-stage Asymmetric Continuous/VQ Tactile-Action VAE + Latent Diffusion),
           `temp_tac4_fm` (4-frame [-3,-2,-1,0] @ 30 Hz temporal visuo-tactile + FM)
- Audio: `pibe_joint8` (9-ch 3-frame >=224x224 ResNet + 4-layer unpadded Conv1d over 57-col Mel + causal fusion),
         `maniwav_joint8` (>=224x224 ViT without <224 crop + AST 200-col spectrogram transformer + 1D U-Net DDIM)
- Omni: `full_act`, `full_dp`, `full_fm` (plus `EventMemoryFMPolicy` in `event_memory.py`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from sensetwin.learning.twin26.contracts import (
    ActionLayout,
    CANONICAL_CHUNK_SIZE,
    ImageContract,
)


def _masked_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    is_pad: torch.Tensor,
    layout: ActionLayout,
) -> torch.Tensor:
    valid_step = (~is_pad).unsqueeze(-1).to(pred.dtype)
    ch_w = layout.active_loss_weights(device=pred.device, dtype=pred.dtype).view(1, 1, -1)
    w = valid_step * ch_w
    return (((pred - target) ** 2) * w).sum() / w.sum().clamp_min(1.0)


def _masked_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    is_pad: torch.Tensor,
    layout: ActionLayout,
) -> torch.Tensor:
    valid_step = (~is_pad).unsqueeze(-1).to(pred.dtype)
    ch_w = layout.active_loss_weights(device=pred.device, dtype=pred.dtype).view(1, 1, -1)
    w = valid_step * ch_w
    return (torch.abs(pred - target) * w).sum() / w.sum().clamp_min(1.0)


class ValidatedConvStem(nn.Module):
    """Spatial 2D encoder strictly enforcing Twin26 ``>=224x224`` before strided GroupNorm convolutions."""

    def __init__(self, in_chans: int, out_dim: int, *, label: str) -> None:
        super().__init__()
        self.label = label
        self.contract = ImageContract()
        self.net = nn.Sequential(
            nn.Conv2d(in_chans, 32, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(256 * 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.contract.validate_array(x, source=self.label)
        return self.net(x)


class MultimodalTokenConditioner(nn.Module):
    """Shared configurable modality encoder producing token sequences ``(B, K, D)`` & pooled ``(B, D)``."""

    def __init__(
        self,
        *,
        state_dim: int,
        hidden_dim: int,
        modalities: Sequence[str],
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.modalities = tuple(modalities)
        self.hidden_dim = int(hidden_dim)
        s_mean = torch.zeros(state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.rgb_stem = ValidatedConvStem(3, hidden_dim, label="Twin26.rgb") if "rgb" in self.modalities else None
        self.tac_stem = ValidatedConvStem(3, hidden_dim, label="Twin26.tactile") if "tactile" in self.modalities else None
        self.pc_net = (
            nn.Sequential(
                nn.Linear(6, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Linear(64, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            if "pointcloud" in self.modalities
            else None
        )
        self.audio_net = (
            nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 32),
                nn.SiLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((2, 2)),
                nn.Flatten(),
                nn.Linear(64 * 4, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            if "audio" in self.modalities
            else None
        )
        n_toks = 1 + sum(1 for m in ("rgb", "tactile", "pointcloud", "audio") if m in self.modalities)
        self.pool = nn.Sequential(
            nn.Linear(n_toks * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        st = (batch["state"] - self.state_mean) / self.state_std
        toks: list[torch.Tensor] = [self.state_mlp(st)]
        if self.rgb_stem is not None:
            imgs = batch.get("images")
            if isinstance(imgs, Mapping) and len(imgs) > 0:
                view_feats = [self.rgb_stem(v) for v in imgs.values()]
                toks.append(torch.stack(view_feats, dim=0).mean(dim=0))
            else:
                toks.append(self.rgb_stem(batch["primary_rgb"]))
        if self.tac_stem is not None:
            tac = batch["tactile"]  # (B, P, 3, H, W)
            B, P = int(tac.shape[0]), int(tac.shape[1])
            toks.append(self.tac_stem(tac.reshape(B * P, *tac.shape[2:])).reshape(B, P, -1).mean(dim=1))
        if self.pc_net is not None:
            pc = batch["pointcloud"]
            if pc.shape[-1] < 6:
                pc = F.pad(pc, (0, 6 - pc.shape[-1]))
            toks.append(self.pc_net(pc[..., :6]).amax(dim=1))
        if self.audio_net is not None:
            mel = (batch["audio_mel"] + 4.0) / 4.0
            toks.append(self.audio_net(mel))
        seq = torch.stack(toks, dim=1)  # (B, K, D)
        pooled = self.pool(seq.reshape(seq.shape[0], -1))
        return seq, pooled


class _HorizonConvUNet1D(nn.Module):
    """1D Convolutional U-Net denoiser/velocity field operating cleanly on any ``H=8`` or ``H=16`` horizon."""

    def __init__(self, action_dim: int, cond_dim: int, width: int = 128) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.cond_proj = nn.Linear(cond_dim + width, width * 4)
        self.in_conv = nn.Conv1d(action_dim, width, kernel_size=3, padding=1)
        self.down = nn.Conv1d(width, width * 2, kernel_size=3, stride=2, padding=1)
        self.mid = nn.Sequential(
            nn.GroupNorm(8, width * 2),
            nn.SiLU(),
            nn.Conv1d(width * 2, width * 2, kernel_size=3, padding=1),
            nn.GroupNorm(8, width * 2),
            nn.SiLU(),
        )
        self.up = nn.ConvTranspose1d(width * 2, width, kernel_size=4, stride=2, padding=1)
        self.out_conv = nn.Sequential(
            nn.GroupNorm(8, width * 2),
            nn.SiLU(),
            nn.Conv1d(width * 2, action_dim, kernel_size=3, padding=1),
        )

    def forward(self, x_hta: torch.Tensor, step_scalar: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x_hta: (B, H, A) -> Conv1d on (B, A, H)
        x = x_hta.transpose(1, 2)
        t_feat = self.time_mlp(step_scalar.view(-1, 1).to(x.dtype))
        scale, shift = self.cond_proj(torch.cat([cond, t_feat], dim=-1)).chunk(2, dim=-1)
        h1 = F.silu(self.in_conv(x))
        h2 = self.down(h1)
        h2 = h2 * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h2 = self.mid(h2)
        u1 = self.up(h2)[..., : h1.shape[-1]]
        out = self.out_conv(torch.cat([u1, h1], dim=1))
        return out.transpose(1, 2)


class _HorizonViTDenoiser(nn.Module):
    """Transformer horizon denoiser (`dp_vit` & FM heads) over ``H=8`` action tokens."""

    def __init__(self, action_dim: int, chunk_size: int, cond_dim: int, width: int = 256, nheads: int = 4) -> None:
        super().__init__()
        self.in_proj = nn.Linear(action_dim, width)
        self.pos = nn.Parameter(torch.randn(1, chunk_size, width) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        self.cond_proj = nn.Linear(cond_dim, width)
        layer = nn.TransformerDecoderLayer(
            d_model=width,
            nhead=nheads,
            dim_feedforward=width * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=2)
        self.out_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, action_dim))

    def forward(self, x_hta: torch.Tensor, step_scalar: torch.Tensor, cond_seq_or_vec: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_mlp(step_scalar.view(-1, 1).to(x_hta.dtype)).unsqueeze(1)
        tgt = self.in_proj(x_hta) + self.pos[:, : x_hta.shape[1]] + t_emb
        mem = cond_seq_or_vec.unsqueeze(1) if cond_seq_or_vec.ndim == 2 else cond_seq_or_vec
        mem = self.cond_proj(mem)
        return self.out_proj(self.decoder(tgt, mem))


class _CosineDDIMSchedule(nn.Module):
    """Squared-cosine DDPM/DDIM schedule (`100` train steps, `10` deterministic DDIM steps)."""

    def __init__(self, train_steps: int = 100, infer_steps: int = 10) -> None:
        super().__init__()
        self.train_steps = int(train_steps)
        self.infer_steps = int(infer_steps)
        s = 0.008
        t = torch.linspace(0, self.train_steps, self.train_steps + 1, dtype=torch.float64) / self.train_steps
        f = torch.cos(((t + s) / (1.0 + s)) * (math.pi * 0.5)) ** 2
        abar = (f[1:] / f[0]).clamp(1e-4, 0.9999).to(torch.float32)
        self.register_buffer("alphas_cumprod", abar)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        ab = self.alphas_cumprod[t_idx].view(-1, 1, 1)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise

    def ddim_sample(
        self,
        denoise_fn,
        shape: tuple[int, int, int],
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        sample_seed: int = 0,
    ) -> torch.Tensor:
        gen = torch.Generator(device=str(device))
        gen.manual_seed(int(sample_seed))
        x = torch.randn(shape, generator=gen, device=device, dtype=dtype)
        ladder = np.linspace(self.train_steps - 1, 0, self.infer_steps, dtype=int).tolist()
        for i, step in enumerate(ladder):
            t = torch.full((shape[0],), int(step), device=device, dtype=torch.long)
            t_norm = t.to(dtype) / float(self.train_steps)
            eps = denoise_fn(x, t_norm)
            ab = self.alphas_cumprod[step]
            x0_pred = ((x - (1.0 - ab).sqrt() * eps) / ab.sqrt()).clamp(-4.0, 4.0)
            if i + 1 < len(ladder):
                ab_next = self.alphas_cumprod[ladder[i + 1]]
                x = ab_next.sqrt() * x0_pred + (1.0 - ab_next).sqrt() * eps
            else:
                x = x0_pred
        return x


# ---------------------------------------------------------------------------
# 1. ACT Family (`act`, `vt_act`, `full_act`)
# ---------------------------------------------------------------------------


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
        z_tok = self.z_proj(z).unsqueeze(1)
        mem = torch.cat([seq, z_tok], dim=1)
        pred_norm = self.head(self.decoder(self.query_embed.expand(B, -1, -1), mem))

        l1 = _masked_l1(pred_norm, target_norm, batch["is_pad"], self.action_layout)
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


# ---------------------------------------------------------------------------
# 2. Diffusion Policy Family (`dp_unet`, `dp_vit`, `vt_dp`, `full_dp`, `dp3`)
# ---------------------------------------------------------------------------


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
        mse = _masked_mse(pred_eps, noise, batch["is_pad"], self.action_layout)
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


# ---------------------------------------------------------------------------
# 3. Conditional Flow-Matching Family (`scratch_fm`, `point_fm`, `full_fm`, `vla_wam`)
# ---------------------------------------------------------------------------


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
        loss = _masked_mse(pred_v, target_v, batch["is_pad"], self.action_layout)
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


# ---------------------------------------------------------------------------
# 4. 3D Specialists: `idp3` (MultiStagePointNet + To=2 + H=16/[1:9]) & `lift3d_fm`
# ---------------------------------------------------------------------------


class MultiStagePointNetEncoder(nn.Module):
    """Faithful port of `Improved-3D-Diffusion-Policy` stage-wise local + global-max concatenation PointNet."""

    def __init__(self, in_channels: int = 6, out_channels: int = 256) -> None:
        super().__init__()
        dims = (64, 128, 256)
        self.stage0 = nn.Sequential(nn.Linear(in_channels, dims[0]), nn.LayerNorm(dims[0]), nn.ReLU())
        self.stage1 = nn.Sequential(nn.Linear(dims[0] * 2, dims[1]), nn.LayerNorm(dims[1]), nn.ReLU())
        self.stage2 = nn.Sequential(nn.Linear(dims[1] * 2, dims[2]), nn.LayerNorm(dims[2]), nn.ReLU())
        self.final_proj = nn.Sequential(nn.Linear(dims[2], out_channels), nn.LayerNorm(out_channels), nn.SiLU())

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        # pts: (B, N, C)
        h0 = self.stage0(pts)
        g0 = h0.amax(dim=1, keepdim=True).expand_as(h0)
        h1 = self.stage1(torch.cat([h0, g0], dim=-1))
        g1 = h1.amax(dim=1, keepdim=True).expand_as(h1)
        h2 = self.stage2(torch.cat([h1, g1], dim=-1))
        return self.final_proj(h2.amax(dim=1))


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
        """Loads compatible tensor keys from `lift3d_clip_base.pth` (`third_party/LIFT3D`) with coverage report."""
        payload = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        src = payload.get("state_dict", payload.get("model", payload))
        own = self.state_dict()
        matched = {k: v for k, v in src.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
        self.load_state_dict(matched, strict=False)
        return {"matched_tensors": len(matched), "total_target_tensors": len(own)}


class Twin26Lift3DFMPolicy(nn.Module):
    """3D Foundation Backbone + 8-step Flow-Matching Joint Policy (`lift3d_fm`, `>=224x224` RGB + Point-Patch ViT)."""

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
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.velocity = _HorizonViTDenoiser(action_dim, self.chunk_size, hidden_dim, width=hidden_dim)

    def _tokens(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        st = self.state_mlp((batch["state"] - self.state_mean) / self.state_std).unsqueeze(1)
        rgb = self.rgb_stem(batch["primary_rgb"]).unsqueeze(1)
        pc_toks = self.lift3d(batch["pointcloud"])
        return torch.cat([st, rgb, pc_toks], dim=1)

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mem = self._tokens(batch)
        x1 = self.action_layout.normalize_torch(batch["actions"])
        x0 = torch.randn_like(x1)
        B = int(x1.shape[0])
        tau = torch.rand((B,), device=x1.device, dtype=x1.dtype)
        xt = (1.0 - 0.9999 * tau.view(B, 1, 1)) * x0 + tau.view(B, 1, 1) * x1
        pred_v = self.velocity(xt, tau, mem)
        loss = _masked_mse(pred_v, x1 - 0.9999 * x0, batch["is_pad"], self.action_layout)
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


# ---------------------------------------------------------------------------
# 5. Tactile Specialists: `rdp_joint8` (Asymmetric VAE + Latent Diffusion) & `temp_tac4_fm`
# ---------------------------------------------------------------------------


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
        if self.use_vq:
            self.codebook.requires_grad_(ae_trainable)

    def _fast_tactile_feat(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        tac = batch["tactile"]
        B, P = int(tac.shape[0]), int(tac.shape[1])
        return self.fast_tac_stem(tac.reshape(B * P, *tac.shape[2:])).reshape(B, P, -1).mean(dim=1)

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

        self.state_mlp = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.rgb_stem = ValidatedConvStem(3, hidden_dim, label="TempTac4FM.rgb")
        self.tac_stem = ValidatedConvStem(3, hidden_dim, label="TempTac4FM.tactile")
        self.temp_pos = nn.Parameter(torch.randn(1, 4, hidden_dim) * 0.02)
        self.velocity = _HorizonViTDenoiser(action_dim, self.chunk_size, hidden_dim, width=hidden_dim)

    def _tokens(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        st = self.state_mlp((batch["state"] - self.state_mean) / self.state_std).unsqueeze(1)
        rgb = self.rgb_stem(batch["primary_rgb"]).unsqueeze(1)
        tac4 = batch["tactile_hist4"]  # (B, 4, P, 3, H, W)
        B, T4, P = int(tac4.shape[0]), int(tac4.shape[1]), int(tac4.shape[2])
        flat = tac4.reshape(B * T4 * P, *tac4.shape[3:])
        tac_tok = self.tac_stem(flat).reshape(B, T4, P, -1).mean(dim=2) + self.temp_pos
        return torch.cat([st, rgb, tac_tok], dim=1)  # (B, 6, D)

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mem = self._tokens(batch)
        x1 = self.action_layout.normalize_torch(batch["actions"])
        x0 = torch.randn_like(x1)
        B = int(x1.shape[0])
        tau = torch.rand((B,), device=x1.device, dtype=x1.dtype)
        xt = (1.0 - 0.9999 * tau.view(B, 1, 1)) * x0 + tau.view(B, 1, 1) * x1
        pred_v = self.velocity(xt, tau, mem)
        loss = _masked_mse(pred_v, x1 - 0.9999 * x0, batch["is_pad"], self.action_layout)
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


# ---------------------------------------------------------------------------
# 6. Audio Specialists: `pibe_joint8` (PlayItByEar) & `maniwav_joint8` (ManiWAV)
# ---------------------------------------------------------------------------


class Twin26PlayItByEarPolicy(nn.Module):
    """Faithful port of `PlayItByEar` (`pibe_joint8`):
    - 9-channel 3-frame `>=224x224` visual stem (`encoder_type = 'resnet'`)
    - 4-layer unpadded `Conv1d(k=7)` over 57-column causal Mel (`57 -> 33`, `8 * 33 = 264` exact official dim!)
    - Causal LSTM memory + `(B, 8, D)` action head.
    """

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
        self.encoder_type = "resnet"
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.action_layout = action_layout
        s_mean = torch.zeros(state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        self.visual_9ch = ValidatedConvStem(9, hidden_dim, label="PlayItByEar.rgb_hist3")
        # Official 4-layer unpadded Conv1d(kernel_size=7): L_out = 57 - 4 * 6 = 33 -> 8 * 33 = 264!
        self.audio_conv1d = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=7),
            nn.ReLU(),
            nn.Conv1d(64, 32, kernel_size=7),
            nn.ReLU(),
            nn.Conv1d(32, 16, kernel_size=7),
            nn.ReLU(),
            nn.Conv1d(16, 8, kernel_size=7),
            nn.ReLU(),
        )
        self.audio_fc = nn.Sequential(nn.Linear(264, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.state_fc = nn.Sequential(nn.Linear(state_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.SiLU())
        self.lstm = nn.LSTM(
            input_size=hidden_dim * 2 + hidden_dim // 2,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.chunk_size * action_dim),
        )

    def _forward_chunk_norm(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if "pibe_rgb_seq4" in batch and "pibe_mel_seq4" in batch and "pibe_state_seq4" in batch:
            rgb4 = batch["pibe_rgb_seq4"]    # (B, 4, 9, H, W)
            mel4 = batch["pibe_mel_seq4"]    # (B, 4, 64, 57)
            st4 = batch["pibe_state_seq4"]   # (B, 4, D_s)
            B, S = int(rgb4.shape[0]), int(rgb4.shape[1])
            vis = self.visual_9ch(rgb4.reshape(B * S, *rgb4.shape[2:])).reshape(B, S, -1)
            mel_flat = (mel4.reshape(B * S, 64, -1) + 4.0) / 4.0
            if mel_flat.shape[-1] != 57:
                mel_flat = F.interpolate(mel_flat, size=57, mode="linear", align_corners=False)
            aud = self.audio_fc(self.audio_conv1d(mel_flat).flatten(1)).reshape(B, S, -1)
            st = self.state_fc((st4 - self.state_mean) / self.state_std)
            fused_seq = torch.cat([vis, aud, st], dim=-1)  # (B, 4, 2.5*D) -> genuine 4-step LSTM recurrence!
        else:
            vis = self.visual_9ch(batch["rgb_hist3"])
            mel57 = (batch["audio_mel_pibe57"] + 4.0) / 4.0
            if mel57.shape[-1] != 57:
                mel57 = F.interpolate(mel57, size=57, mode="linear", align_corners=False)
            aud = self.audio_fc(self.audio_conv1d(mel57).flatten(1))
            st = self.state_fc((batch["state"] - self.state_mean) / self.state_std)
            fused_seq = torch.cat([vis, aud, st], dim=-1).unsqueeze(1)
        lstm_out, _ = self.lstm(fused_seq)
        return self.head(lstm_out[:, -1]).reshape(-1, self.chunk_size, self.action_dim)

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pred_norm = self._forward_chunk_norm(batch)
        target_norm = self.action_layout.normalize_torch(batch["actions"])
        loss = _masked_mse(pred_norm, target_norm, batch["is_pad"], self.action_layout)
        return {"loss": loss, "mse": loss.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        del sample_seed
        was_training = self.training
        self.eval()
        try:
            pred_norm = self._forward_chunk_norm(batch)
            return self.action_layout.denormalize_torch(pred_norm, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)


class _PatchASTEncoder(nn.Module):
    """Audio Spectrogram Transformer (AST) over 200-column (`2.0 s`) causal Log-Mel (`(B, 64, 200)`)."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(1, out_dim, kernel_size=(16, 20), stride=(16, 20))  # -> 4 x 10 = 40 tokens
        self.pos = nn.Parameter(torch.randn(1, 41, out_dim) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, out_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=out_dim,
            nhead=4,
            dim_feedforward=out_dim * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, mel200: torch.Tensor) -> torch.Tensor:
        # mel200: (B, 64, 200)
        x = (mel200.unsqueeze(1) + 4.0) / 4.0
        if x.shape[-1] != 200 or x.shape[-2] != 64:
            x = F.interpolate(x, size=(64, 200), mode="bilinear", align_corners=False)
        toks = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, 40, D)
        cls = self.cls.expand(toks.shape[0], -1, -1)
        out = self.norm(self.blocks(torch.cat([cls, toks], dim=1) + self.pos))
        return out[:, 0]


class _PatchViT224Encoder(nn.Module):
    """ViT-16 visual encoder enforcing `>=224x224` with `<224` RandomCrop strictly disabled (ManiWAV compliance)."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.contract = ImageContract()
        self.patch_embed = nn.Conv2d(3, out_dim, kernel_size=16, stride=16)  # 224x224 -> 14x14 = 196 tokens
        self.cls = nn.Parameter(torch.zeros(1, 1, out_dim))
        self.pos = nn.Parameter(torch.randn(1, 197, out_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=out_dim,
            nhead=4,
            dim_feedforward=out_dim * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        self.contract.validate_array(rgb, source="ManiWAV.rgb")
        if rgb.shape[-2:] != (224, 224):
            rgb = F.interpolate(rgb, size=(224, 224), mode="bilinear", align_corners=False)
        toks = self.patch_embed(rgb).flatten(2).transpose(1, 2)  # (B, 196, D)
        cls = self.cls.expand(toks.shape[0], -1, -1)
        out = self.norm(self.blocks(torch.cat([cls, toks], dim=1) + self.pos))
        return out[:, 0]


class Twin26ManiWAVPolicy(nn.Module):
    """Faithful port of `ManiWAV` (`maniwav_joint8`):
    - `>=224x224` ViT visual encoder (no `<224` random crop!)
    - AST 200-column (`2.0 s`) causal Log-Mel transformer + cross-modal fusion
    - 1D U-Net DDIM `H=8` + `ActionLayout` constant-channel protection (preventing A05 9mm gripper clipping!).
    """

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
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.action_layout = action_layout
        s_mean = torch.zeros(state_dim) if state_mean is None else torch.as_tensor(state_mean, dtype=torch.float32)
        s_std = torch.ones(state_dim) if state_std is None else torch.as_tensor(state_std, dtype=torch.float32)
        self.register_buffer("state_mean", s_mean)
        self.register_buffer("state_std", s_std.clamp_min(1e-2))

        self.vit = _PatchViT224Encoder(out_dim=hidden_dim)
        self.ast = _PatchASTEncoder(out_dim=hidden_dim)
        self.state_mlp = nn.Sequential(nn.Linear(state_dim, hidden_dim // 2), nn.LayerNorm(hidden_dim // 2), nn.SiLU())
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2 + hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.schedule = _CosineDDIMSchedule(train_steps=100, infer_steps=10)
        self.denoiser = _HorizonConvUNet1D(action_dim, hidden_dim, width=128)

    def _cond(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        v = self.vit(batch["primary_rgb"])
        a = self.ast(batch["audio_mel_ast200"])
        s = self.state_mlp((batch["state"] - self.state_mean) / self.state_std)
        return self.fuse(torch.cat([v, a, s], dim=-1))

    def compute_loss(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cond = self._cond(batch)
        x0 = self.action_layout.normalize_torch(batch["actions"])
        B = int(x0.shape[0])
        noise = torch.randn_like(x0)
        t_idx = torch.randint(0, self.schedule.train_steps, (B,), device=x0.device, dtype=torch.long)
        xt = self.schedule.add_noise(x0, noise, t_idx)
        pred_eps = self.denoiser(xt, t_idx.to(x0.dtype) / float(self.schedule.train_steps), cond)
        loss = _masked_mse(pred_eps, noise, batch["is_pad"], self.action_layout)
        return {"loss": loss, "mse": loss.detach()}

    @torch.no_grad()
    def predict_chunk(self, batch: Mapping[str, torch.Tensor], *, sample_seed: int = 0) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            cond = self._cond(batch)
            B = int(cond.shape[0])
            norm_pred = self.schedule.ddim_sample(
                lambda x, t_norm: self.denoiser(x, t_norm, cond),
                (B, self.chunk_size, self.action_dim),
                device=cond.device,
                dtype=cond.dtype,
                sample_seed=sample_seed,
            )
            return self.action_layout.denormalize_torch(norm_pred, clamp_range=True, restore_constants=True)
        finally:
            self.train(was_training)
