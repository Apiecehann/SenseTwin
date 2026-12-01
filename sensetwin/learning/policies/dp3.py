"""3D Diffusion Policy (DP3): hierarchical 3D point-cloud conditioning with DDIM action-chunk denoising."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from sensetwin.learning.policies.base import ModelPolicyBase
from sensetwin.learning.policies.denoisers import Denoiser, DenoiserCfg, build_denoiser
from sensetwin.learning.policies.diffusion_network import _StepEmbedding
from sensetwin.learning.policies.diffusion_schedule import DIFFUSION_SCHEDULES, GaussianDiffusion
from sensetwin.learning.policies.encoders import SensorsCfg, build_encoder, sensed_arrays
from sensetwin.learning.policies.normalize import Normalizer

__all__ = ["DP3Config", "DP3Net", "DP3Policy"]


@dataclass(frozen=True, slots=True)
class DP3Config:
    """Configuration for 3D Diffusion Policy (`model: dp3`)."""

    observation_dim: int
    action_dim: int
    chunk_size: int = 16
    denoiser: DenoiserCfg = field(default_factory=DenoiserCfg)
    embed_dim: int = 128
    point_dim: int = 256
    diffusion_steps: int = 100
    inference_steps: int = 10
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    beta_schedule: str = "squaredcos"
    sample_seed: int = 0
    sensors: SensorsCfg = field(default_factory=SensorsCfg)

    def __post_init__(self) -> None:
        for name in (
            "observation_dim",
            "action_dim",
            "chunk_size",
            "embed_dim",
            "point_dim",
            "diffusion_steps",
            "inference_steps",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive; got {getattr(self, name)}")
        if self.embed_dim % 2:
            raise ValueError(f"embed_dim must be even; got {self.embed_dim}")
        if not 0.0 < self.beta_start <= self.beta_end < 1.0:
            raise ValueError(f"invalid beta range ({self.beta_start}, {self.beta_end})")
        if self.beta_schedule not in DIFFUSION_SCHEDULES:
            raise ValueError(f"beta_schedule must be one of {list(DIFFUSION_SCHEDULES)}; got {self.beta_schedule!r}")
        if self.inference_steps > self.diffusion_steps:
            raise ValueError(f"inference_steps ({self.inference_steps}) > diffusion_steps ({self.diffusion_steps})")
        if not isinstance(self.denoiser, DenoiserCfg):
            raise TypeError(f"denoiser must be DenoiserCfg; got {type(self.denoiser).__name__}")
        if not isinstance(self.sensors, SensorsCfg):
            raise TypeError(f"sensors must be SensorsCfg; got {type(self.sensors).__name__}")

    def condition_dim(self) -> int:
        n_sens = len(self.sensors.effective_encoders())
        return 2 * int(self.embed_dim) + n_sens * int(self.point_dim)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_dim": int(self.observation_dim),
            "action_dim": int(self.action_dim),
            "chunk_size": int(self.chunk_size),
            "denoiser": self.denoiser.to_dict(),
            "embed_dim": int(self.embed_dim),
            "point_dim": int(self.point_dim),
            "diffusion_steps": int(self.diffusion_steps),
            "inference_steps": int(self.inference_steps),
            "beta_start": float(self.beta_start),
            "beta_end": float(self.beta_end),
            "beta_schedule": self.beta_schedule,
            "sample_seed": int(self.sample_seed),
            "sensors": self.sensors.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DP3Config":
        fields = dict(payload)
        fields["denoiser"] = DenoiserCfg.from_dict(fields.get("denoiser", {}))
        fields["sensors"] = SensorsCfg.from_dict(fields.get("sensors", {}))
        return cls(**fields)


class DP3Net(nn.Module):
    """DP3 compact 3D geometry + multimodal condition encoder paired with a horizon denoiser."""

    def __init__(self, config: DP3Config, *, load_pretrained: bool = True) -> None:
        super().__init__()
        self.config = config
        w = int(config.point_dim)
        self.step_embed = _StepEmbedding(int(config.embed_dim), int(config.embed_dim))
        self.state_mlp = nn.Sequential(
            nn.Linear(int(config.observation_dim), int(config.embed_dim)),
            nn.LayerNorm(int(config.embed_dim)),
            nn.Mish(),
            nn.Linear(int(config.embed_dim), int(config.embed_dim)),
        )
        self.encoders = (
            nn.ModuleList(
                [build_encoder(entry, w, load_pretrained=load_pretrained) for entry in config.sensors.effective_encoders()]
            )
            if config.sensors.has_sensors
            else None
        )
        self.pool_proj = (
            nn.ModuleList(
                [
                    nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.Mish())
                    for _ in config.sensors.effective_encoders()
                ]
            )
            if config.sensors.has_sensors
            else None
        )
        self.denoiser: Denoiser = build_denoiser(
            config.denoiser, int(config.action_dim), int(config.chunk_size), config.condition_dim()
        )

    def condition(
        self, timestep: torch.Tensor, observation: torch.Tensor, sensed: Mapping[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        batch = int(observation.shape[0])
        arrays = sensed_arrays(sensed, self.config.sensors, batch=batch, named="this DP3 policy")
        parts = [self.step_embed(timestep), self.state_mlp(observation)]
        if arrays and self.encoders is not None and self.pool_proj is not None:
            entries = self.config.sensors.effective_encoders()
            read: dict[str, int] = {}
            for encoder, proj, entry in zip(self.encoders, self.pool_proj, entries, strict=True):
                pos = read.get(entry.group, 0)
                read[entry.group] = pos + 1
                encoded = encoder(encoder.prepare(arrays[entry.group][:, pos]))
                # DP3 max-pooling over geometric / spatial tokens preserves sharp 3D contact features
                pooled = encoded.features.amax(dim=1)
                parts.append(proj(pooled))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        observation: torch.Tensor,
        sensed: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return self.denoiser(sample, self.condition(timestep, observation, sensed=sensed))


class DP3Policy(ModelPolicyBase):
    """3D Diffusion Policy (`MODEL_NAME = 'dp3'`) with fast 10-step DDIM sampling."""

    MODEL_NAME = "dp3"

    def __init__(
        self,
        config: DP3Config,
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
        self.model = DP3Net(config, load_pretrained=load_pretrained)
        self.diffusion = GaussianDiffusion(config)

    @property
    def inference_steps(self) -> int:
        return len(self.diffusion.timesteps())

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
            return self.normalizer.denormalize_action(self.sample(normalized, sensed=sensed))
        assert is_pad is not None
        actions = actions[:, : self.chunk_size]
        is_pad = is_pad[:, : self.chunk_size]
        if int(actions.shape[1]) != self.chunk_size:
            raise ValueError(f"expected chunk_size {self.chunk_size}, got {int(actions.shape[1])}")
        clean = self.normalizer.normalize_action(actions).transpose(1, 2)
        noise = torch.randn_like(clean)
        timestep = torch.randint(0, self.diffusion.steps, (int(clean.shape[0]),), device=clean.device, dtype=torch.long)
        predicted = self.model(self.diffusion.corrupt(clean, noise, timestep), timestep, normalized, sensed=sensed)
        return self.diffusion.squared_error(predicted, noise, is_pad)

    def sample(self, observation: torch.Tensor, sensed: Mapping[str, torch.Tensor] | None = None) -> torch.Tensor:
        stated = self.normalizer.action_range
        if stated is None:
            raise ValueError("DP3 sampling requires normalizer fitted with action_range")
        bounds = tuple(self.normalizer.normalize_action(end).reshape(1, -1, 1).to(observation.device) for end in stated)
        batch = int(observation.shape[0])
        gen = torch.Generator(device=str(observation.device))
        gen.manual_seed(int(self.config.sample_seed))
        sample = torch.randn(
            (batch, int(self.config.action_dim), self.chunk_size),
            generator=gen,
            device=observation.device,
            dtype=torch.float32,
        )
        ladder = self.diffusion.timesteps()
        for idx, step in enumerate(ladder):
            timestep = torch.full((batch,), int(step), device=observation.device, dtype=torch.long)
            predicted = self.model(sample, timestep, observation, sensed=sensed)
            following = ladder[idx + 1] if idx + 1 < len(ladder) else None
            sample = self.diffusion.denoise(sample, predicted, timestep, following, bounds)
        return sample.transpose(1, 2)
