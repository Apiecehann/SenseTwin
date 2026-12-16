"""ODE-Policy: continuous-time velocity-field action policy via Conditional Flow-Matching & deterministic ODE solvers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from sensetwin.learning.policies.base import ModelPolicyBase
from sensetwin.learning.policies.denoisers import Denoiser, DenoiserCfg, build_denoiser
from sensetwin.learning.policies.diffusion_network import _StepEmbedding
from sensetwin.learning.policies.encoders import SensorsCfg, build_encoder, sensed_arrays
from sensetwin.learning.policies.normalize import Normalizer

__all__ = ["ODE_SOLVERS", "ODEConfig", "ODENet", "ODEPolicy"]

ODE_SOLVERS: tuple[str, ...] = ("euler", "midpoint", "rk4")


@dataclass(frozen=True, slots=True)
class ODEConfig:
    """Configuration for continuous-time ODE-Policy (`model: ode`)."""

    observation_dim: int
    action_dim: int
    chunk_size: int = 16
    denoiser: DenoiserCfg = field(default_factory=DenoiserCfg)
    embed_dim: int = 128
    ode_steps: int = 10
    solver: str = "midpoint"
    sigma_min: float = 1e-4
    sample_seed: int = 0
    sensors: SensorsCfg = field(default_factory=SensorsCfg)

    def __post_init__(self) -> None:
        for name in ("observation_dim", "action_dim", "chunk_size", "embed_dim", "ode_steps"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive; got {getattr(self, name)}")
        if self.embed_dim % 2:
            raise ValueError(f"embed_dim must be even; got {self.embed_dim}")
        if self.solver not in ODE_SOLVERS:
            raise ValueError(f"solver must be one of {ODE_SOLVERS}; got {self.solver!r}")
        if not 0.0 <= self.sigma_min < 1.0:
            raise ValueError(f"sigma_min must be in [0, 1); got {self.sigma_min}")
        if not isinstance(self.denoiser, DenoiserCfg):
            raise TypeError(f"denoiser must be DenoiserCfg; got {type(self.denoiser).__name__}")
        if not isinstance(self.sensors, SensorsCfg):
            raise TypeError(f"sensors must be SensorsCfg; got {type(self.sensors).__name__}")

    def condition_dim(self) -> int:
        return 2 * int(self.embed_dim) + len(self.sensors.effective_encoders()) * int(self.denoiser.width)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_dim": int(self.observation_dim),
            "action_dim": int(self.action_dim),
            "chunk_size": int(self.chunk_size),
            "denoiser": self.denoiser.to_dict(),
            "embed_dim": int(self.embed_dim),
            "ode_steps": int(self.ode_steps),
            "solver": self.solver,
            "sigma_min": float(self.sigma_min),
            "sample_seed": int(self.sample_seed),
            "sensors": self.sensors.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ODEConfig":
        fields = dict(payload)
        fields["denoiser"] = DenoiserCfg.from_dict(fields.get("denoiser", {}))
        fields["sensors"] = SensorsCfg.from_dict(fields.get("sensors", {}))
        return cls(**fields)


class ODENet(nn.Module):
    """Time-conditioned multimodal velocity field $v_\\theta(x_\\tau, \\tau, o_t)$."""

    def __init__(self, config: ODEConfig, *, load_pretrained: bool = True) -> None:
        super().__init__()
        self.config = config
        self.time_embed = _StepEmbedding(int(config.embed_dim), int(config.embed_dim))
        self.obs_embed = nn.Sequential(
            nn.Linear(int(config.observation_dim), int(config.embed_dim)),
            nn.Mish(),
            nn.Linear(int(config.embed_dim), int(config.embed_dim)),
        )
        self.encoders = (
            nn.ModuleList(
                [
                    build_encoder(entry, int(config.denoiser.width), load_pretrained=load_pretrained)
                    for entry in config.sensors.effective_encoders()
                ]
            )
            if config.sensors.has_sensors
            else None
        )
        self.velocity_head: Denoiser = build_denoiser(
            config.denoiser, int(config.action_dim), int(config.chunk_size), config.condition_dim()
        )

    def encode_obs(
        self, observation: torch.Tensor, sensed: Mapping[str, torch.Tensor] | None = None
    ) -> list[torch.Tensor]:
        batch = int(observation.shape[0])
        arrays = sensed_arrays(sensed, self.config.sensors, batch=batch, named="this ODE policy")
        parts = [self.obs_embed(observation)]
        if arrays and self.encoders is not None:
            entries = self.config.sensors.effective_encoders()
            read: dict[str, int] = {}
            for encoder, entry in zip(self.encoders, entries, strict=True):
                pos = read.get(entry.group, 0)
                read[entry.group] = pos + 1
                encoded = encoder(encoder.prepare(arrays[entry.group][:, pos]))
                feats = encoded.features
                if encoded.pos is not None and encoded.pos.shape == feats.shape:
                    salience = torch.softmax(feats.norm(dim=-1, keepdim=True), dim=1)
                    parts.append((salience * (feats + encoded.pos)).sum(dim=1))
                else:
                    parts.append(feats.mean(dim=1))
        return parts

    def velocity(self, x_tau: torch.Tensor, tau: torch.Tensor, obs_parts: list[torch.Tensor]) -> torch.Tensor:
        t_scaled = tau * 1000.0
        cond = torch.cat([self.time_embed(t_scaled), *obs_parts], dim=-1)
        return self.velocity_head(x_tau, cond)

    def forward(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        observation: torch.Tensor,
        sensed: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.velocity(x_tau, tau, self.encode_obs(observation, sensed=sensed))


class ODEPolicy(ModelPolicyBase):
    """Continuous-time ODE-Policy (`MODEL_NAME = 'ode'`) trained with Conditional Flow-Matching."""

    MODEL_NAME = "ode"

    def __init__(
        self,
        config: ODEConfig,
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
        self.model = ODENet(config, load_pretrained=load_pretrained)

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
            return self.normalizer.denormalize_action(self.integrate(normalized, sensed=sensed))
        assert is_pad is not None
        actions = actions[:, : self.chunk_size]
        is_pad = is_pad[:, : self.chunk_size]
        if int(actions.shape[1]) != self.chunk_size:
            raise ValueError(f"expected chunk_size {self.chunk_size}, got {int(actions.shape[1])}")

        x1 = self.normalizer.normalize_action(actions).transpose(1, 2)  # (B, A, T)
        x0 = torch.randn_like(x1)
        batch = int(x1.shape[0])
        tau = torch.rand((batch,), device=x1.device, dtype=torch.float32)
        tau_b = tau.view(batch, 1, 1)
        s_min = float(self.config.sigma_min)

        x_tau = (1.0 - (1.0 - s_min) * tau_b) * x0 + tau_b * x1
        target_v = x1 - (1.0 - s_min) * x0
        pred_v = self.model(x_tau, tau, normalized, sensed=sensed)

        valid = (~is_pad).unsqueeze(1).to(dtype=pred_v.dtype)  # (B, 1, T)
        sq = ((pred_v - target_v) ** 2) * valid
        denom = (valid.sum() * int(x1.shape[1])).clamp_min(1.0)
        loss = sq.sum() / denom
        return {"loss": loss, "mse": loss.detach()}

    def integrate(self, observation: torch.Tensor, sensed: Mapping[str, torch.Tensor] | None = None) -> torch.Tensor:
        batch = int(observation.shape[0])
        obs_parts = self.model.encode_obs(observation, sensed=sensed)
        gen = torch.Generator(device=str(observation.device))
        gen.manual_seed(int(self.config.sample_seed))
        x = torch.randn(
            (batch, int(self.config.action_dim), self.chunk_size),
            generator=gen,
            device=observation.device,
            dtype=torch.float32,
        )
        steps = int(self.config.ode_steps)
        dt = 1.0 / float(steps)
        solver = self.config.solver
        for i in range(steps):
            t0 = torch.full((batch,), i * dt, device=observation.device, dtype=torch.float32)
            if solver == "euler":
                x = x + dt * self.model.velocity(x, t0, obs_parts)
            elif solver == "midpoint":
                k1 = self.model.velocity(x, t0, obs_parts)
                t_mid = torch.full((batch,), (i + 0.5) * dt, device=observation.device, dtype=torch.float32)
                k2 = self.model.velocity(x + 0.5 * dt * k1, t_mid, obs_parts)
                x = x + dt * k2
            else:  # rk4
                t_mid = torch.full((batch,), (i + 0.5) * dt, device=observation.device, dtype=torch.float32)
                t1 = torch.full((batch,), (i + 1.0) * dt, device=observation.device, dtype=torch.float32)
                k1 = self.model.velocity(x, t0, obs_parts)
                k2 = self.model.velocity(x + 0.5 * dt * k1, t_mid, obs_parts)
                k3 = self.model.velocity(x + 0.5 * dt * k2, t_mid, obs_parts)
                k4 = self.model.velocity(x + dt * k3, t1, obs_parts)
                x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        if self.normalizer.action_range is not None:
            lo = self.normalizer.normalize_action(self.normalizer.action_range[0]).reshape(1, -1, 1).to(x.device)
            hi = self.normalizer.normalize_action(self.normalizer.action_range[1]).reshape(1, -1, 1).to(x.device)
            x = torch.clamp(x, lo, hi)
        return x.transpose(1, 2)
