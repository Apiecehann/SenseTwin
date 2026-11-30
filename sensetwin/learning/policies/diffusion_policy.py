"""Diffusion Policy as a model policy: the sampler, the loss, and what a run reaches it through.

`DiffusionPolicy` is :class:`policy.base.ModelPolicyBase` with a denoiser behind it: training returns the noise's
mean squared error over the valid rows, and inference walks the ladder from a seeded draw, each rung's estimate
bounded into the range the demonstrations covered. It is separate from the network and the schedule because those
two say what is computed and this one says how a run reaches it and what a checkpoint carries back.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from sensetwin.learning.policies.base import ModelPolicyBase
from sensetwin.learning.policies.diffusion_config import DiffusionConfig
from sensetwin.learning.policies.diffusion_network import DiffusionNet
from sensetwin.learning.policies.diffusion_schedule import GaussianDiffusion
from sensetwin.learning.policies.normalize import Normalizer


class DiffusionPolicy(ModelPolicyBase):
    """Diffusion Policy as a model policy: an observation mapping in, a chunk of actions out, in the environment's units.

    Satisfies :class:`policy.interfaces.ModelPolicy` structurally, so
    :class:`~policy.adapter.ModelController` can step an environment with it. What it shares with every other model
    policy — the groups it reads, the channels it was trained on, the sensed inputs it reads arrays of, and one ``act`` that
    answers a chunk without gradients — is :class:`policy.base.ModelPolicyBase`; what is here is the condition, the
    denoiser it is handed to, the schedule and the sampling loop.

    One answered chunk costs :attr:`inference_steps` forward passes of the denoiser, which is the number a budget is
    compared at: ACT answers one chunk per pass and this answers one per ladder.

    Args:
        config: The architecture's shape and its schedule.
        normalizer: The statistics the model's inputs and outputs are in.
        groups: Observation groups this model is handed, in the order their channels are concatenated. The order is
            what its input dimensions mean, so it is part of the model's identity and travels in the checkpoint.
        observation_names: Channel names the model was trained on, in column order, for the record and for a mistaken
            selection to be visible.
        action_names: Channel names it answers, in column order.
        metadata: Anything else worth carrying with the weights - the checkpoint's own provenance.
        space: The coordinate space the dataset it was trained on expressed its actions in - ``"joint"`` or ``"ee"``,
            from that dataset's own record; empty for a model that does not say.
        representation: How those actions were anchored - ``"absolute"``, ``"relative"`` or ``"delta"``; empty for a
            model that does not say.
        load_pretrained: Whether an encoder configured to start pretrained may fetch its weights; ``False`` is the
            checkpoint load's (see :class:`DiffusionNet`).
    """

    MODEL_NAME = "dp"

    def __init__(
        self,
        config: DiffusionConfig,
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
        self.model = DiffusionNet(config, load_pretrained=load_pretrained)
        self.diffusion = GaussianDiffusion(config)

    @property
    def inference_steps(self) -> int:
        """How many denoising steps one answered chunk costs [network passes]. """
        return len(self.diffusion.timesteps())

    def forward(
        self,
        observation: Mapping[str, torch.Tensor],
        sensed: Mapping[str, torch.Tensor] | None = None,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Either samples a chunk (inference) or returns the noise-prediction loss (training).

        One method for the two, as in the reference implementation: a policy that is handed a demonstrated chunk is
        being trained and a policy that is not is being asked, and the shapes already say which. The training timestep
        and the noise are drawn from the ambient generators, which `tools/train_task.py --seed` seeds
        (`tools.train_task.seed_everything`); the two draws the *loop* makes — the split and the shuffling — use their
        own generator, and neither is the sampler's own.

        Args:
            observation: Group name to a ``(batch, dim)`` tensor.
            sensed: Observation group name to that group's array, in the renderer's layout, prepared by each input's own
                encoder — when the configuration reads sensed groups.
            actions: ``(batch, chunk, action_dim)`` the demonstrated chunk, in the environment's units, to train on.
            is_pad: ``(batch, chunk)`` bool marking its padded tail; required with it.

        Returns:
            Without ``actions``: the ``(batch, chunk_size, action_dim)`` chunk, in the environment's units. With them:
            ``{"loss", "mse"}``, the mean squared error on the noise.

        Raises:
            ValueError: If a demonstrated chunk is not exactly ``chunk_size`` steps long, naming the horizon and the
                length that arrived.
        """
        values = self.observation_tensor(observation)
        normalized = self.normalizer.normalize_observation(values)
        if actions is None:
            if is_pad is not None:
                raise ValueError("is_pad marks a demonstrated chunk's padding, so it needs the chunk it describes")
            return self.normalizer.denormalize_action(self.sample(normalized, sensed=sensed))
        assert is_pad is not None
        actions = actions[:, : self.chunk_size]
        is_pad = is_pad[:, : self.chunk_size]
        if int(actions.shape[1]) != self.chunk_size:
            raise ValueError(
                f"a demonstrated chunk is exactly the model's {self.chunk_size} steps and this one holds "
                f"{int(actions.shape[1])}; tools/train_task.py pads a chunk that runs past the end of its episode with "
                f"the episode's last action and marks it in is_pad, so a shorter one means it was never padded"
            )
        normalized_actions = self.normalizer.normalize_action(actions)
        # The chunk is convolved along its horizon, so the network's own layout is (batch, action_dim, chunk).
        clean = normalized_actions.transpose(1, 2)
        noise = torch.randn_like(clean)
        timestep = torch.randint(
            0, self.diffusion.steps, (int(clean.shape[0]),), device=clean.device, dtype=torch.long
        )
        predicted = self.model(
            self.diffusion.corrupt(clean, noise, timestep), timestep, normalized, sensed=sensed
        )
        return self.diffusion.squared_error(predicted, noise, is_pad)

    def sample(
        self, observation: torch.Tensor, sensed: Mapping[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Returns a chunk by denoising noise, in normalised units.

        The starting noise comes from a generator seeded by :attr:`DiffusionConfig.sample_seed` and created here, per
        call, rather than from the ambient RNG: a call is then a function of its observation, an evaluation of a
        checkpoint is reproducible to the bit, and the price — the same observation always yields the same sample — is
        stated in the module docstring rather than left to whichever call happened to come first.

        Each rung's estimate of the chunk is bounded into the range the demonstrations covered
        (:attr:`policy.normalize.Normalizer.action_range`), which is what a diffusion sampler has to do: the estimate at
        the noisiest rung is divided by ``sqrt(alphas_cumprod)`` — about a thousandth of a 100-step schedule — so an
        unbounded one is the noise the call started from rather than an answer.

        Args:
            observation: ``(batch, observation_dim)`` in normalised units.
            sensed: Observation group name to that group's array, in the renderer's layout, when the configuration reads
                sensed groups.

        Returns:
            ``(batch, chunk_size, action_dim)``, normalised and inside the demonstrated range.

        Raises:
            ValueError: If the normaliser states no range for the actions, naming it: statistics assembled from a mean
                and a deviation do not say how large a chunk can be, and a sampler that guessed a multiple of the
                deviation would be bounding the answer with a number nobody measured.
        """
        stated = self.normalizer.action_range
        if stated is None:
            raise ValueError(
                "this model is sampled by estimating a chunk at every step and bounding the estimate, and its "
                "normaliser states no range for the actions; statistics with a mean and a deviation alone do not say "
                "how large an answer can be. A normaliser fitted from a dataset carries the range "
                "(policy.normalize.Normalizer.from_arrays), so this is a checkpoint or a model built by hand rather "
                "than one tools/train_task.py wrote"
            )
        bounds = tuple(
            self.normalizer.normalize_action(end).reshape(1, -1, 1).to(observation.device) for end in stated
        )
        batch = int(observation.shape[0])
        generator = torch.Generator(device=str(observation.device))
        generator.manual_seed(int(self.config.sample_seed))
        sample = torch.randn(
            (batch, int(self.config.action_dim), self.chunk_size),
            generator=generator,
            device=observation.device,
            dtype=torch.float32,
        )
        ladder = self.diffusion.timesteps()
        for index, step in enumerate(ladder):
            timestep = torch.full((batch,), int(step), device=observation.device, dtype=torch.long)
            predicted = self.model(sample, timestep, observation, sensed=sensed)
            following = ladder[index + 1] if index + 1 < len(ladder) else None
            sample = self.diffusion.denoise(sample, predicted, timestep, following, bounds)
        return sample.transpose(1, 2)
