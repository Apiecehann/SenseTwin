"""The noise schedule, the arithmetic that uses it, and the sampler's own steps.

`diffusion_betas` states the per-step noise variances a schedule names, and `GaussianDiffusion` holds the two tables
that arithmetic is made of as buffers: a checkpoint then carries the schedule its tensors were trained against rather
than a loader recomputing one from fields somebody could have edited. Both are separate from the configuration that
names a schedule and from the network that answers the noise, which is what lets a file state one without the other.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from sensetwin.learning.policies.diffusion_config import DiffusionConfig


DIFFUSION_SCHEDULES: tuple[str, ...] = ("linear", "squaredcos")
"""The noise schedules a configuration may name [-].

``linear`` ramps the per-step noise variance from ``beta_start`` to ``beta_end`` over the training steps (Ho et al.,
2020 — the original DDPM schedule); ``squaredcos`` takes ``alphabar(t) = cos((t/T + s)/(1 + s) * pi/2)**2`` and caps one
step's beta at :data:`BETA_CAP` (Nichol & Dhariwal, 2021 — ``squaredcos_cap_v2`` in the reference implementation, and
the schedule the released Diffusion Policy configurations state).
"""

BETA_CAP: float = 0.999
"""Largest per-step noise variance either schedule may state [-]; one step that removes a whole chunk is not a step."""

COSINE_SHIFT: float = 0.008
"""``s`` in the cosine schedule's ``alphabar`` [-]. A small offset, so that the last step is not exactly zero noise;
the value the published ``betas_for_alpha_bar`` uses."""


def diffusion_betas(*, steps: int, schedule: str, beta_start: float, beta_end: float) -> torch.Tensor:
    """Returns the per-step noise variances one schedule states.

    Args:
        steps: Training timesteps [-].
        schedule: One of :data:`DIFFUSION_SCHEDULES`.
        beta_start: First step's variance [-]; read by the ``linear`` schedule only.
        beta_end: Last step's variance [-]; read by the ``linear`` schedule only.

    Returns:
        ``(steps,)`` float32, each entry at most :data:`BETA_CAP`.

    Raises:
        ValueError: If the schedule is not one of the two, naming it and the ones there are.
    """
    if schedule == "linear":
        return torch.linspace(float(beta_start), float(beta_end), int(steps), dtype=torch.float32)
    if schedule == "squaredcos":

        def alphabar(t: float) -> float:
            """Returns the cumulative signal strength at fraction ``t`` of the schedule [-]."""
            return math.cos((t + COSINE_SHIFT) / (1.0 + COSINE_SHIFT) * math.pi / 2.0) ** 2

        return torch.tensor(
            [min(1.0 - alphabar((index + 1) / steps) / alphabar(index / steps), BETA_CAP) for index in range(steps)],
            dtype=torch.float32,
        )
    raise ValueError(f"a noise schedule is one of {list(DIFFUSION_SCHEDULES)}; got {schedule!r}")


class GaussianDiffusion(nn.Module):
    """The noise schedule, and the arithmetic steps that use it.

    A module rather than configuration values, because its two tables — ``betas`` and ``alphas_cumprod`` — are
    **buffers**: they move with ``policy.to(device)``, and they are in a checkpoint's weights, so a file carries the
    schedule its tensors were trained against instead of a loader recomputing it from fields somebody could have edited.

    Args:
        config: The schedule to build.
    """

    def __init__(self, config: DiffusionConfig) -> None:
        super().__init__()
        betas = diffusion_betas(
            steps=int(config.diffusion_steps),
            schedule=config.beta_schedule,
            beta_start=float(config.beta_start),
            beta_end=float(config.beta_end),
        )
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", torch.cumprod(1.0 - betas, dim=0))
        self.steps = int(config.diffusion_steps)
        """Training timesteps [-]; the grid ``alphas_cumprod`` is indexed by."""
        self.sample_steps = int(config.inference_steps)
        """Steps one call denoises [-]; at most :attr:`steps`."""

    def corrupt(self, actions: torch.Tensor, noise: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """Returns ``x_t``: the chunk with ``noise`` mixed into it at ``timestep``.

        Args:
            actions: ``(batch, action_dim, chunk)`` in normalised units.
            noise: The same shape, standard normal.
            timestep: ``(batch,)`` int64 steps of the training grid.

        Returns:
            The same shape: the signal that step's strength leaves, plus the noise it has become.
        """
        strength = self.alphas_cumprod[timestep].reshape(-1, 1, 1)
        return strength.sqrt() * actions + (1.0 - strength).sqrt() * noise

    def squared_error(
        self, predicted: torch.Tensor, noise: torch.Tensor, is_pad: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Returns the objective: the mean squared error on the noise, over the valid rows of the horizon.

        The objective **is** the reported term here, so ``"loss"`` and ``"mse"`` are the same number: one is what is
        back-propagated and the other is what it is made of, and the loop reads whatever a model names
        (:class:`policy.interfaces.TrainablePolicy`). Masking the padded tail is what makes a batch's loss independent
        of how much padding it happened to contain, and what keeps the gradient of the frames nearest an episode's end
        from being the weakest — the same reasoning as ACT's L1.

        Args:
            predicted: ``(batch, action_dim, chunk)`` the noise the network predicts.
            noise: The same shape, the noise that was mixed in.
            is_pad: ``(batch, chunk)`` bool, true where the chunk ran past the end of its episode.

        Returns:
            ``{"loss": ..., "mse": ...}``, both the same scalar tensor.
        """
        valid = (~is_pad).unsqueeze(1).to(dtype=predicted.dtype)
        squared = (predicted - noise) ** 2
        entries = (valid.sum() * squared.shape[1]).clamp(min=1.0)
        mse = (squared * valid).sum() / entries
        return {"loss": mse, "mse": mse}

    def predicted_actions(
        self,
        sample: torch.Tensor,
        predicted_noise: torch.Tensor,
        timestep: torch.Tensor,
        bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Returns the chunk the model says a noisy sample came from: DDIM's ``x0_hat``.

        The estimate is divided by ``sqrt(alphas_cumprod)``, which is about a thousandth at the noisiest step of a
        100-step schedule, so an unclipped estimate there is unbounded: any error in the predicted noise, however
        small, is multiplied by a thousand. ``bounds`` is what the published implementation does about it
        (``clip_sample``, into the range its normalisation maps the demonstrations onto) and what this repository does
        with the range :meth:`policy.normalize.Normalizer.action_range` states — without it the ladder does not
        converge, which is measured in `tests/policy/test_diffusion.py`.

        Args:
            sample: ``(batch, action_dim, chunk)`` the noisy chunk.
            predicted_noise: The same shape, the network's answer.
            timestep: ``(batch,)`` int64 steps.
            bounds: ``(low, high)`` to clamp the estimate into, each broadcastable to the estimate, or ``None`` for no
                bound.

        Returns:
            The same shape; an estimate rather than a sample.
        """
        strength = self.alphas_cumprod[timestep].reshape(-1, 1, 1)
        estimated = (sample - (1.0 - strength).sqrt() * predicted_noise) / strength.sqrt()
        if bounds is None:
            return estimated
        low, high = bounds
        return torch.maximum(torch.minimum(estimated, high), low)

    def denoise(
        self,
        sample: torch.Tensor,
        predicted_noise: torch.Tensor,
        timestep: torch.Tensor | int,
        next_timestep: int | None,
        bounds: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Returns one DDIM step: the sample at ``next_timestep``, with ``eta = 0``.

        The deterministic form of the sampler: the estimate of the chunk is kept and the noise the *next* rung of the
        ladder would have added is put back, which is what makes a call a function of the noise it started from rather
        than of a coin flipped at every step. ``next_timestep`` of ``None`` is the last rung, where the estimate itself
        is the answer.

        Args:
            sample: ``(batch, action_dim, chunk)`` at ``timestep``.
            predicted_noise: The network's answer for it.
            timestep: The step being undone.
            next_timestep: The step being moved to, or ``None`` at the end of the ladder.
            bounds: ``(low, high)`` to clamp the chunk estimate into, or ``None``; see
                :meth:`predicted_actions`.

        Returns:
            The same shape at ``next_timestep``, or the estimated chunk when there is none.
        """
        estimated = self.predicted_actions(sample, predicted_noise, timestep, bounds)
        if next_timestep is None:
            return estimated
        strength = self.alphas_cumprod[int(next_timestep)].reshape(-1, 1, 1)
        return strength.sqrt() * estimated + (1.0 - strength).sqrt() * predicted_noise

    def timesteps(self) -> tuple[int, ...]:
        """Returns the training steps one call denoises, in descending order [-].

        Evenly spaced over the training grid and deduplicated, so a ladder shorter than the schedule is a coarser walk
        over the *same* schedule rather than a second one: the published configuration denoises 100 steps of 100, and a
        run that wants a cheaper call states fewer and gets the steps the grid has.

        Returns:
            The steps, noisiest first; ``inference_steps`` of them, or fewer when the schedule has fewer.
        """
        count = min(int(self.sample_steps), int(self.steps))
        if count <= 1:
            return (int(self.steps) - 1,)
        rungs = [round(index * (self.steps - 1) / (count - 1)) for index in range(count)]
        return tuple(sorted({int(rung) for rung in rungs}, reverse=True))
