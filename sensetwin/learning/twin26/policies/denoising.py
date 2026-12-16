"""Horizon denoisers and the shared diffusion schedule."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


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
