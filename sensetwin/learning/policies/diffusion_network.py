"""The network: a noisy chunk, a step and an observation in; the noise out.

`DiffusionNet` builds the condition once per call - the step through its own sine embedding, the observation through
a small MLP, and one pooled vector per sensed input (`policy.encoders`) - and hands it to whichever denoiser the
configuration names (`policy.denoisers`). It is separate from the model policy because a network is a shape, and the
policy is a schedule, a sampler and a checkpoint around one.
"""

from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import nn

from sensetwin.learning.policies.denoisers import Denoiser, build_denoiser
from sensetwin.learning.policies.diffusion_config import DiffusionConfig
from sensetwin.learning.policies.encoders import build_encoder, sensed_arrays


class _StepEmbedding(nn.Module):
    """The timestep, as a vector: a sine ladder of the step, then a two-layer MLP.

    Args:
        dim: Width of the ladder [-]; even, one sine and one cosine per frequency.
        out_dim: Width of what the MLP answers [-].
    """

    def __init__(self, dim: int, out_dim: int) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, out_dim), nn.Mish(), nn.Linear(out_dim, out_dim))

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        """Returns ``(batch, out_dim)`` for a ``(batch,)`` tensor of steps."""
        half = self.dim // 2
        ladder = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=timestep.device, dtype=torch.float32) / max(half - 1, 1)
        )
        angles = timestep.to(dtype=torch.float32).reshape(-1, 1) * ladder.reshape(1, -1)
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=-1))


class DiffusionNet(nn.Module):
    """The model's network: a noisy chunk, a step and an observation in; the noise out.

    Two halves, and the split is what makes the network a variation rather than a fixed architecture. The **condition** is
    built once per call (:meth:`condition`): the step through its own sine embedding, the observation through one small
    MLP, and each sensed input through the encoder that reads it (:mod:`policy.encoders`), one vector per input by
    averaging that encoder's cells. The **denoiser** reads that condition and the noisy chunk and answers the noise
    (:mod:`policy.denoisers`): the published one-dimensional convolutional U-Net, or a transformer over the horizon,
    named by the configuration. :func:`~policy.encoders.build_encoder` is handed the denoiser's own width, so an input's
    projected cells are as wide as the network computes in — the same bargain ACT makes.

    Args:
        config: The architecture's shape and which denoiser mixes the horizon.
        load_pretrained: Whether an encoder configured to start pretrained may fetch its weights. ``False`` builds the
            same architecture with random ones, which is what loading a checkpoint wants: the file carries every weight,
            so a download would be overwritten and an offline evaluation would need the network
            (:func:`policy.checkpoint.load_policy`).
    """

    def __init__(self, config: DiffusionConfig, *, load_pretrained: bool = True) -> None:
        super().__init__()
        self.config = config
        condition_dim = config.condition_dim()
        self.step_embed = _StepEmbedding(int(config.embed_dim), int(config.embed_dim))
        self.observation_embed = nn.Sequential(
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
        self.denoiser: Denoiser = build_denoiser(
            config.denoiser, int(config.action_dim), int(config.chunk_size), condition_dim
        )

    def condition(
        self, timestep: torch.Tensor, observation: torch.Tensor, sensed: Mapping[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Returns the vector every block is conditioned on, ``(batch, condition_dim)``.

        Args:
            timestep: ``(batch,)`` int64 steps of the training grid.
            observation: ``(batch, observation_dim)`` in normalised units.
            sensed: Observation group name to that group's array, in the renderer's layout
                ``(batch, inputs, height, width, channels)``, handed to each input's encoder which prepares its own
                array. Required exactly when the configuration reads sensed groups.

        Returns:
            ``(batch, condition_dim)``.

        Raises:
            ValueError: If a group the model reads did not arrive, if one arrived that it does not read, or if an
                array's axes do not match the batch, the group's inputs and its channel count — each naming both sides.
        """
        batch = int(observation.shape[0])
        arrays = sensed_arrays(sensed, self.config.sensors, batch=batch, named="this diffusion policy")
        parts = [self.step_embed(timestep), self.observation_embed(observation)]
        if arrays and self.encoders is not None:
            entries = self.config.sensors.effective_encoders()
            read: dict[str, int] = {}
            for encoder, entry in zip(self.encoders, entries, strict=True):
                position = read.get(entry.group, 0)
                read[entry.group] = position + 1
                encoded = encoder(encoder.prepare(arrays[entry.group][:, position]))
                feats = encoded.features
                if encoded.pos is not None and encoded.pos.shape == feats.shape:
                    salience = torch.softmax(feats.norm(dim=-1, keepdim=True), dim=1)
                    parts.append((salience * (feats + encoded.pos)).sum(dim=1))
                else:
                    parts.append(feats.mean(dim=1))
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        observation: torch.Tensor,
        sensed: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Returns the noise the denoiser predicts was mixed into ``sample``.

        Args:
            sample: ``(batch, action_dim, chunk)`` — the noisy chunk, the action axis *first*, because both denoisers mix
                along the horizon.
            timestep: ``(batch,)`` int64 steps of the training grid.
            observation: ``(batch, observation_dim)`` in normalised units.
            sensed: Observation group name to that group's array, in the renderer's layout, when the configuration reads
                sensed groups.

        Returns:
            ``(batch, action_dim, chunk)``, in the units ``sample`` is in.
        """
        return self.denoiser(sample, self.condition(timestep, observation, sensed=sensed))
