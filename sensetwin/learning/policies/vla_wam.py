"""Multi-Rate Dual-Path VLA & WAM Policy (`model: vla_wam`).

Provides practical reference code bridging Vision-Language-Action (VLA, e.g. pi_0.5 / OpenVLA) and
World-Action Models (WAM) with high-frequency multisensory manipulation:
- **Slow Path (5-10 Hz)**: Encodes visual-semantic / world-state tokens (with caching over `slow_stride` steps,
  plus an `attach_slow_backbone` hook for external VLM / WAM checkpoints).
- **Fast Path (30-100 Hz)**: Fuses proprioception, 3D geometry, visuo-tactile, and contact audio tokens via
  zero-initialized Gated Cross-Attention (`tanh(alpha)`) into a continuous Flow-ODE action head.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn

from sensetwin.learning.policies.base import ModelPolicyBase
from sensetwin.learning.policies.diffusion_network import _StepEmbedding
from sensetwin.learning.policies.encoders import CAMERA_GROUP, SensorsCfg, build_encoder, sensed_arrays
from sensetwin.learning.policies.normalize import Normalizer

__all__ = ["GatedCrossAttentionBlock", "VLAWAMConfig", "VLAWAMNet", "VLAWAMPolicy"]


@dataclass(frozen=True, slots=True)
class VLAWAMConfig:
    """Configuration for Multi-Rate VLA / WAM Policy (`model: vla_wam`)."""

    observation_dim: int
    action_dim: int
    chunk_size: int = 16
    hidden_dim: int = 256
    nheads: int = 4
    fast_layers: int = 2
    slow_stride: int = 6
    ode_steps: int = 8
    dropout: float = 0.1
    sample_seed: int = 0
    sensors: SensorsCfg = field(default_factory=SensorsCfg)

    def __post_init__(self) -> None:
        for name in ("observation_dim", "action_dim", "chunk_size", "hidden_dim", "nheads", "fast_layers", "slow_stride", "ode_steps"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive; got {getattr(self, name)}")
        if self.hidden_dim % self.nheads != 0:
            raise ValueError(f"hidden_dim ({self.hidden_dim}) must be divisible by nheads ({self.nheads})")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1); got {self.dropout}")
        if not isinstance(self.sensors, SensorsCfg):
            raise TypeError(f"sensors must be SensorsCfg; got {type(self.sensors).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_dim": int(self.observation_dim),
            "action_dim": int(self.action_dim),
            "chunk_size": int(self.chunk_size),
            "hidden_dim": int(self.hidden_dim),
            "nheads": int(self.nheads),
            "fast_layers": int(self.fast_layers),
            "slow_stride": int(self.slow_stride),
            "ode_steps": int(self.ode_steps),
            "dropout": float(self.dropout),
            "sample_seed": int(self.sample_seed),
            "sensors": self.sensors.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "VLAWAMConfig":
        fields = dict(payload)
        fields["sensors"] = SensorsCfg.from_dict(fields.get("sensors", {}))
        return cls(**fields)


class GatedCrossAttentionBlock(nn.Module):
    """Flamingo-style `tanh(alpha)` gated cross-attention + self-attention block for fast multisensory bypass."""

    def __init__(self, d_model: int, nheads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nheads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nheads, dropout=dropout, batch_first=True)
        self.alpha_attn = nn.Parameter(torch.zeros(1))
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.alpha_ff = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        h = self.norm_self(x)
        sa, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + sa
        ca, _ = self.cross_attn(self.norm_q(x), self.norm_kv(context), self.norm_kv(context), need_weights=False)
        x = x + torch.tanh(self.alpha_attn) * ca
        x = x + torch.tanh(self.alpha_ff) * self.ff(self.norm_ff(x))
        return x


class VLAWAMNet(nn.Module):
    """Dual-path Slow VLM/WAM Semantic Trunk + Fast 3D/Tactile/Audio Gated Cross-Attention Flow Action Head."""

    def __init__(self, config: VLAWAMConfig, *, load_pretrained: bool = True) -> None:
        super().__init__()
        self.config = config
        d = int(config.hidden_dim)
        self.state_token = nn.Sequential(nn.Linear(int(config.observation_dim), d), nn.LayerNorm(d), nn.GELU())
        self.action_in = nn.Linear(int(config.action_dim), d)
        self.action_pos = nn.Parameter(torch.randn(1, int(config.chunk_size), d) * 0.02)
        self.time_embed = _StepEmbedding(d if d % 2 == 0 else d + 1, d)

        entries = config.sensors.effective_encoders()
        self.entries = entries
        self.encoders = (
            nn.ModuleList([build_encoder(entry, d, load_pretrained=load_pretrained) for entry in entries])
            if entries
            else None
        )
        # Learnable summary query for slow semantic VLM/WAM stream when no cameras are present
        self.default_slow_token = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList(
            [GatedCrossAttentionBlock(d, int(config.nheads), float(config.dropout)) for _ in range(int(config.fast_layers))]
        )
        self.out_norm = nn.LayerNorm(d)
        self.action_out = nn.Linear(d, int(config.action_dim))
        self._external_slow_fn: Callable[[Mapping[str, torch.Tensor] | None, int, torch.device], torch.Tensor] | None = None

    def encode_dual_path(
        self,
        observation: torch.Tensor,
        sensed: Mapping[str, torch.Tensor] | None = None,
        *,
        cached_slow: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = int(observation.shape[0])
        arrays = sensed_arrays(sensed, self.config.sensors, batch=batch, named="this VLA/WAM policy")
        slow_tokens: list[torch.Tensor] = []
        fast_tokens: list[torch.Tensor] = [self.state_token(observation).unsqueeze(1)]

        if self._external_slow_fn is not None and cached_slow is None:
            slow_tokens.append(self._external_slow_fn(sensed, batch, observation.device))

        if arrays and self.encoders is not None:
            read: dict[str, int] = {}
            for encoder, entry in zip(self.encoders, self.entries, strict=True):
                pos = read.get(entry.group, 0)
                read[entry.group] = pos + 1
                if entry.group == CAMERA_GROUP and cached_slow is not None:
                    continue
                tokens = encoder(encoder.prepare(arrays[entry.group][:, pos])).features
                if entry.group == CAMERA_GROUP:
                    slow_tokens.append(tokens)
                else:
                    # High-rate 3D pointcloud, visuo-tactile, and streaming audio bypass
                    fast_tokens.append(tokens)

        if cached_slow is not None:
            slow_ctx = cached_slow
        elif slow_tokens:
            slow_ctx = torch.cat(slow_tokens, dim=1)
        else:
            slow_ctx = self.default_slow_token.expand(batch, -1, -1)

        fast_ctx = torch.cat(fast_tokens, dim=1)
        return slow_ctx, fast_ctx

    def velocity(
        self, x_tau: torch.Tensor, tau: torch.Tensor, slow_ctx: torch.Tensor, fast_ctx: torch.Tensor
    ) -> torch.Tensor:
        # x_tau: (B, T, A)
        t_tok = self.time_embed(tau * 1000.0).unsqueeze(1)
        h = self.action_in(x_tau) + self.action_pos + t_tok
        context = torch.cat([slow_ctx, fast_ctx], dim=1)
        for blk in self.blocks:
            h = blk(h, context)
        return self.action_out(self.out_norm(h))


class VLAWAMPolicy(ModelPolicyBase):
    """Multi-Rate Dual-Path VLA / WAM Policy (`MODEL_NAME = 'vla_wam'`)."""

    MODEL_NAME = "vla_wam"

    def __init__(
        self,
        config: VLAWAMConfig,
        normalizer: Normalizer,
        *,
        groups: Sequence[str] = ("policy",),
        observation_names: Sequence[str] = (),
        action_names: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        space: str = "",
        representation: str = "",
        load_pretrained: bool = True,
    ) -> None:
        super().__init__(
            config,
            normalizer,
            groups=groups,
            observation_names=observation_names,
            action_names=action_names,
            metadata=metadata,
            space=space,
            representation=representation,
        )
        self.model = VLAWAMNet(config, load_pretrained=load_pretrained)
        self._step_counter: int = 0
        self._cached_slow: torch.Tensor | None = None

    def attach_slow_backbone(
        self, fn: Callable[[Mapping[str, torch.Tensor] | None, int, torch.device], torch.Tensor] | None
    ) -> None:
        """Attach an external VLM / WAM trunk (e.g. pi_0.5, OpenVLA, Fast-WAM) emitting `(B, M, hidden_dim)` tokens."""
        self.model._external_slow_fn = fn
        self.reset()

    def reset(self, env_ids: Any = None) -> None:
        self._step_counter = 0
        self._cached_slow = None

    def forward(
        self,
        observation: Mapping[str, torch.Tensor],
        sensed: Mapping[str, torch.Tensor] | None = None,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        values = self.observation_tensor(observation)
        normalized = self.normalizer.normalize_observation(values)
        if actions is None:
            if is_pad is not None:
                raise ValueError("is_pad requires actions")
            use_cache = (
                self._cached_slow
                if (
                    not self.training
                    and self._cached_slow is not None
                    and self._cached_slow.shape[0] == normalized.shape[0]
                    and (self._step_counter % int(self.config.slow_stride) != 0)
                )
                else None
            )
            slow_ctx, fast_ctx = self.model.encode_dual_path(normalized, sensed=sensed, cached_slow=use_cache)
            if not self.training:
                self._cached_slow = slow_ctx.detach()
                self._step_counter += 1
            return self.normalizer.denormalize_action(self._integrate(slow_ctx, fast_ctx))

        assert is_pad is not None
        actions = actions[:, : self.chunk_size]
        is_pad = is_pad[:, : self.chunk_size]
        if int(actions.shape[1]) != self.chunk_size:
            raise ValueError(f"expected chunk_size {self.chunk_size}, got {int(actions.shape[1])}")

        x1 = self.normalizer.normalize_action(actions)  # (B, T, A)
        x0 = torch.randn_like(x1)
        batch = int(x1.shape[0])
        tau = torch.rand((batch,), device=x1.device, dtype=torch.float32)
        tau_b = tau.view(batch, 1, 1)
        x_tau = (1.0 - 0.9999 * tau_b) * x0 + tau_b * x1
        target_v = x1 - 0.9999 * x0

        slow_ctx, fast_ctx = self.model.encode_dual_path(normalized, sensed=sensed, cached_slow=None)
        pred_v = self.model.velocity(x_tau, tau, slow_ctx, fast_ctx)

        valid = (~is_pad).unsqueeze(-1).to(dtype=pred_v.dtype)
        sq = ((pred_v - target_v) ** 2) * valid
        denom = (valid.sum() * int(x1.shape[2])).clamp_min(1.0)
        loss = sq.sum() / denom
        return {"loss": loss, "mse": loss.detach()}

    def _integrate(self, slow_ctx: torch.Tensor, fast_ctx: torch.Tensor) -> torch.Tensor:
        batch = int(slow_ctx.shape[0])
        gen = torch.Generator(device=str(slow_ctx.device))
        gen.manual_seed(int(self.config.sample_seed))
        x = torch.randn(
            (batch, self.chunk_size, int(self.config.action_dim)),
            generator=gen,
            device=slow_ctx.device,
            dtype=torch.float32,
        )
        steps = int(self.config.ode_steps)
        dt = 1.0 / float(steps)
        for i in range(steps):
            t0 = torch.full((batch,), i * dt, device=slow_ctx.device, dtype=torch.float32)
            t_mid = torch.full((batch,), (i + 0.5) * dt, device=slow_ctx.device, dtype=torch.float32)
            k1 = self.model.velocity(x, t0, slow_ctx, fast_ctx)
            k2 = self.model.velocity(x + 0.5 * dt * k1, t_mid, slow_ctx, fast_ctx)
            x = x + dt * k2
        if self.normalizer.action_range is not None:
            lo = self.normalizer.normalize_action(self.normalizer.action_range[0]).reshape(1, 1, -1).to(x.device)
            hi = self.normalizer.normalize_action(self.normalizer.action_range[1]).reshape(1, 1, -1).to(x.device)
            x = torch.clamp(x, lo, hi)
        return x
