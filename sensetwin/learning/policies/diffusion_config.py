"""Diffusion Policy's configuration: the architecture's shape and its noise schedule.

`DiffusionConfig` is frozen and stored in a checkpoint rather than built beside the network it describes, and the
two nested objects it holds - the denoiser's own shape and the sensor side - are the tiers' own
(`policy.denoisers.DenoiserCfg`, `policy.encoders.SensorsCfg`), so a block's rules about itself are written once;
`deps/settings.py` types a YAML file against these fields, in the order they are declared here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from sensetwin.learning.policies.denoisers import DenoiserCfg
from sensetwin.learning.policies.diffusion_schedule import DIFFUSION_SCHEDULES
from sensetwin.learning.policies.encoders import SensorsCfg


@dataclass(frozen=True, slots=True)
class DiffusionConfig:
    """The architecture's shape and its noise schedule, and nothing about how it is trained.

    The defaults are the published ones (see the module docstring): the U-Net's ``width`` 256 at three levels, a window of
    5, 8 groups per normalisation, a 128-wide step embedding, 100 training timesteps on the cosine schedule, and a
    sampling ladder as long as the training grid. The two the study changes are the task's: the observation and action
    widths. ``chunk_size`` is the horizon the model predicts **and** the horizon a run replays: the published
    configuration's ``n_action_steps`` (replay fewer actions than were predicted) is not modelled, because the runtime
    replays the chunk it is handed, for every model (`policy.adapter.ModelController`).

    The **denoiser** is one field (:class:`policy.denoisers.DenoiserCfg`) and not four: its width, its depth, its window
    and its normalisation groups are the network's own shape, and an architecture that is not a U-Net states a different
    set of the same fields rather than a second configuration type. What is *here* is what every denoiser is handed — the
    horizon, the observation and action widths, the schedule and the condition's own width — so the rules below are the
    ones that hold whichever block is named, and a block's own rules are checked where it is built
    (:func:`policy.denoisers.build_denoiser`).

    Attributes:
        observation_dim: Input observation channels [-].
        action_dim: Action channels the model answers [-].
        chunk_size: Actions per answer [-]; also the horizon the denoiser mixes over.
        denoiser: Which network predicts the noise, and its own shape (:class:`policy.denoisers.DenoiserCfg`); the
            published U-Net by default.
        embed_dim: Width of the timestep embedding and of the observation's own [-]; even, because it is one sine and
            one cosine per frequency.
        diffusion_steps: Training timesteps [-].
        inference_steps: Steps the sampler denoises [-]; at most ``diffusion_steps``, and fewer is a coarser ladder over
            the same schedule.
        beta_start: First step's noise variance [-]; read by the linear schedule.
        beta_end: Last step's noise variance [-]; read by the linear schedule.
        beta_schedule: One of :data:`DIFFUSION_SCHEDULES`.
        sample_seed: Seed of the generator a call draws its starting noise from [-].
        sensors: The sensor side — the sensed inputs this model reads, and the encoder each one is read through
            (:class:`policy.encoders.SensorsCfg`); empty for a model that reads no array.
    """

    observation_dim: int
    action_dim: int
    chunk_size: int = 16
    denoiser: DenoiserCfg = field(default_factory=DenoiserCfg)
    embed_dim: int = 128
    diffusion_steps: int = 100
    inference_steps: int = 100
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
            "diffusion_steps",
            "inference_steps",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} is positive; got {getattr(self, name)}")
        if self.embed_dim % 2:
            raise ValueError(
                f"the step embedding is one sine and one cosine per frequency, so its width is even; got embed_dim "
                f"{self.embed_dim}"
            )
        if not 0.0 < self.beta_start <= self.beta_end < 1.0:
            raise ValueError(
                f"a beta is a variance in (0, 1) and the start is at most the end; got {self.beta_start} and "
                f"{self.beta_end}"
            )
        if self.beta_schedule not in DIFFUSION_SCHEDULES:
            raise ValueError(f"a noise schedule is one of {list(DIFFUSION_SCHEDULES)}; got {self.beta_schedule!r}")
        if self.inference_steps > self.diffusion_steps:
            raise ValueError(
                f"the sampler denoises {self.inference_steps} step(s) of a {self.diffusion_steps}-step schedule; a "
                f"ladder cannot have more rungs than the schedule has steps"
            )
        if not isinstance(self.denoiser, DenoiserCfg):
            # A denoiser that is not one is a field nothing validated: `diffusion.denoiser` would be a string, and the
            # first thing to notice would be a convolution reading a width of None.
            raise TypeError(
                f"a model's denoiser is a policy.denoisers.DenoiserCfg - which network predicts the noise, and its own "
                f"width and depth; got {type(self.denoiser).__name__}"
            )
        if not isinstance(self.sensors, SensorsCfg):
            # A sensor side that is not one is a field nothing validated: `diffusion.sensors` would be a string, and the
            # first thing to notice would be a convolution reading a width of None.
            raise TypeError(
                f"a model's sensor side is a policy.encoders.SensorsCfg - the sensed inputs it reads and the encoder "
                f"each one is read through; got {type(self.sensors).__name__}"
            )
        # Both nested configurations validate themselves where they are built: the denoiser's width and depth where the
        # block is built (`policy.denoisers.build_denoiser`, which is also where a window that is even and a horizon that
        # does not halve are refused), and the sensor side where it is built (`policy.encoders.SensorsCfg`).

    def condition_dim(self) -> int:
        """Returns the width of the vector every block of the denoiser is conditioned on [-].

        The step embedding, the observation's own embedding, and one vector per sensed input (the mean of that input's
        encoder cells). One number per model rather than per batch, which is what lets each block declare its FiLM layer
        when it is built; the sensed vectors are as wide as the denoiser's own width, because the block that reads the
        condition is the block that computes in it.
        """
        return 2 * int(self.embed_dim) + len(self.sensors.effective_encoders()) * int(self.denoiser.width)

    def to_dict(self) -> dict[str, Any]:
        """Returns the configuration as a JSON-able dictionary.

        Returns:
            One entry per field, with ``denoiser`` and ``sensors`` as nested dictionaries.
        """
        return {
            "observation_dim": int(self.observation_dim),
            "action_dim": int(self.action_dim),
            "chunk_size": int(self.chunk_size),
            "denoiser": self.denoiser.to_dict(),
            "embed_dim": int(self.embed_dim),
            "diffusion_steps": int(self.diffusion_steps),
            "inference_steps": int(self.inference_steps),
            "beta_start": float(self.beta_start),
            "beta_end": float(self.beta_end),
            "beta_schedule": self.beta_schedule,
            "sample_seed": int(self.sample_seed),
            "sensors": self.sensors.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DiffusionConfig":
        """Rebuilds a configuration from :meth:`to_dict` output.

        Args:
            payload: The stored configuration.

        Returns:
            The configuration.

        Raises:
            ValueError: If the payload states the U-Net's shape as the four flat fields a configuration written before the
                denoiser tier held, naming them and the nested form instead. Translating them silently would load a file
                whose record of its own architecture is in a shape this version no longer writes, and a checkpoint is the
                one place a reader cannot see what happened.
        """
        stale = sorted({"hidden_dim", "levels", "kernel_size", "n_groups"} & set(payload))
        if stale:
            raise ValueError(
                f"this stored configuration states {stale} as its own fields, which is how a denoiser was written before "
                f"the denoiser tier held its shape; state them under 'denoiser' instead, e.g. "
                f"\"denoiser\": {{\"name\": \"unet\", \"width\": ..., \"depth\": ...}} (policy/denoisers.py)"
            )
        fields = dict(payload)
        fields["denoiser"] = DenoiserCfg.from_dict(fields.get("denoiser", {}))
        fields["sensors"] = SensorsCfg.from_dict(fields.get("sensors", {}))
        return cls(**fields)
