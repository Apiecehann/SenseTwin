"""Per-channel normalisation: the two vectors a model is trained on, put on a common scale.

Every published ACT divides its observation and its action by per-channel statistics computed over the training set,
and the reason is not numerical tidiness: the loss is an L1 over the action's channels, so a channel measured in metres
and a channel that is a joint angle in radians would otherwise be weighted by their units rather than by their
importance. The statistics are part of the checkpoint - a policy evaluated with different ones is a different function,
and nothing in a weight file says which were used.

Two decisions here are measurements rather than preferences:

* **The standard deviation is clamped below at 1e-2.** A channel that never moved in the demonstrations - a wrist the
  scripted expert holds still, say - has a standard deviation of zero, and dividing by it produces infinities on the
  very first batch. ACT's own code clamps at the same value; the constant is kept as :data:`MIN_STD` so the choice is
  visible rather than buried in a ``np.clip`` call.
* **The reduction is done in float64 and stored in float32.** A 30-episode recording is about 10^4 frames, and
  accumulating a variance over them in float32 loses the low bits of exactly the small channels the clamp is about.

**The range the demonstrations covered is carried too, when the statistics were fitted from a dataset.** A sampler that
has to *estimate* a chunk rather than answer one needs to know how large an answer can be - a diffusion policy's
estimate at the noisiest step is divided by ``sqrt(alphas_cumprod)``, which is a thousandth there, so an unbounded
estimate is noise and the published implementation bounds it into the range its normalisation maps the data onto
(``policy.diffusion``). Per-channel minima and maxima are that range for a z-score, and they are optional: statistics
built by hand from a mean and a deviation state no range, and a model that needs one says so by name rather than
guessing a multiple of a standard deviation.

The statistics are a :class:`torch.nn.Module` rather than a pair of arrays so that ``policy.to(device)`` moves them with
the weights: a normaliser left on the CPU while the model is on the GPU is an error that appears on the first forward
pass of an evaluation run, minutes after the checkpoint was loaded.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

__all__ = ["MIN_STD", "Normalizer"]

MIN_STD: float = 1e-2
"""Smallest standard deviation a channel may be divided by [-].

The value ACT's own training code clips to. A channel whose demonstrations never moved it would otherwise divide by
zero, and one divided by a merely small deviation amplifies it into a channel the L1 loss is dominated by.
"""


class Normalizer(nn.Module):
    """Normalises an observation and an action by their per-channel mean and standard deviation.

    Args:
        observation_mean: ``(D_obs,)`` means.
        observation_std: ``(D_obs,)`` standard deviations, each at least :data:`MIN_STD`.
        action_mean: ``(D_action,)`` means.
        action_std: ``(D_action,)`` standard deviations, each at least :data:`MIN_STD`.
        action_low: ``(D_action,)`` smallest value the demonstrations held, or ``None`` for statistics that were not
            fitted from a dataset.
        action_high: ``(D_action,)`` largest, given with ``action_low``.

    Raises:
        ValueError: If the four vectors disagree about a dimension, if only one end of the range is given, or if an end
            of the range is not a per-channel vector whose low is at or below its high.
    """

    def __init__(
        self,
        observation_mean: torch.Tensor,
        observation_std: torch.Tensor,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
        action_low: torch.Tensor | None = None,
        action_high: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("observation_mean", observation_mean.to(dtype=torch.float32).reshape(-1))
        self.register_buffer("observation_std", observation_std.to(dtype=torch.float32).reshape(-1))
        self.register_buffer("action_mean", action_mean.to(dtype=torch.float32).reshape(-1))
        self.register_buffer("action_std", action_std.to(dtype=torch.float32).reshape(-1))
        if (action_low is None) != (action_high is None):
            raise ValueError(
                "the range of the demonstrations is two ends: give the low and the high, or neither. One end alone is "
                "a bound with nothing to be below"
            )
        low = None if action_low is None else action_low.to(dtype=torch.float32).reshape(-1)
        high = None if action_high is None else action_high.to(dtype=torch.float32).reshape(-1)
        if low is not None and (low.shape != self.action_mean.shape or high.shape != self.action_mean.shape):
            raise ValueError(
                f"the action statistics are {tuple(self.action_mean.shape)} wide and the range is "
                f"{tuple(low.shape)}/{tuple(high.shape)}; a range is one end per channel"
            )
        if low is not None and bool((low > high).any()):
            raise ValueError(f"a range's low is at or below its high; got {low.tolist()} above {high.tolist()}")
        # A buffer of `None` is how a normaliser that states no range is carried: `nn.Module` skips it in `to()`,
        # in `state_dict()` and in a strict `load_state_dict`, so a normaliser with a range and one without it are the
        # same class and neither loads the other's missing tensors.
        self.register_buffer("action_low", low)
        self.register_buffer("action_high", high)

    @property
    def observation_dim(self) -> int:
        """Observation channels this normaliser knows about [-]. """
        return int(self.observation_mean.shape[0])

    @property
    def action_dim(self) -> int:
        """Action channels this normaliser knows about [-]. """
        return int(self.action_mean.shape[0])

    @property
    def action_range(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Returns the range the demonstrated actions covered, or ``None`` when the statistics state none [-].

        The low and the high, in the recorded units, one value per channel - or ``None``, which is a statement rather
        than a gap: statistics assembled from a mean and a deviation describe a distribution and not a span, and a
        caller that needs a span says so (:meth:`policy.diffusion.DiffusionPolicy.sample`).
        """
        if self.action_low is None or self.action_high is None:
            return None
        return self.action_low, self.action_high

    @classmethod
    def from_arrays(
        cls,
        observation: np.ndarray,
        action: np.ndarray,
        *,
        min_std: float = MIN_STD,
    ) -> "Normalizer":
        """Computes the statistics of two ``(frames, channels)`` arrays.

        Args:
            observation: Every frame's observation, ``(N, D_obs)``, in any float dtype.
            action: Every frame's action, ``(N, D_action)``.
            min_std: Floor applied to every standard deviation.

        Returns:
            The normaliser, with the range the actions covered.

        Raises:
            ValueError: If either array is not two-dimensional or holds no frames.
        """
        observation = np.asarray(observation, dtype=np.float64)
        action = np.asarray(action, dtype=np.float64)
        if observation.ndim != 2 or action.ndim != 2:
            raise ValueError(f"statistics are per channel over (frames, channels); got {observation.shape} and {action.shape}")
        if observation.shape[0] != action.shape[0]:
            raise ValueError(
                f"an observation and an action per frame; got {observation.shape[0]} and {action.shape[0]}"
            )
        if observation.shape[0] == 0:
            raise ValueError("a normaliser needs at least one frame")
        return cls(
            torch.from_numpy(observation.mean(axis=0)),
            torch.from_numpy(np.clip(observation.std(axis=0), min_std, np.inf)),
            torch.from_numpy(action.mean(axis=0)),
            torch.from_numpy(np.clip(action.std(axis=0), min_std, np.inf)),
            torch.from_numpy(action.min(axis=0)),
            torch.from_numpy(action.max(axis=0)),
        )

    # ------------------------------------------------------------------ the two vectors

    def normalize_observation(self, observation: torch.Tensor) -> torch.Tensor:
        """Returns the observation's channels centred and scaled.

        Args:
            observation: ``(..., D_obs)``.

        Returns:
            The same shape, normalised.
        """
        return (observation - self.observation_mean) / self.observation_std

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        """Returns the action's channels centred and scaled.

        Args:
            action: ``(..., D_action)``.

        Returns:
            The same shape, normalised.
        """
        return (action - self.action_mean) / self.action_std

    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        """Returns normalised action channels in the environment's own units.

        The inverse of :meth:`normalize_action`, and the step that makes a model's output an action a run can step with:
        everything inside a policy is in normalised space, and only this method and its counterpart move between the
        two.

        Args:
            action: ``(..., D_action)`` normalised.

        Returns:
            The same shape, in the recorded units.
        """
        return action * self.action_std + self.action_mean

    # ------------------------------------------------------------------ checkpointing

    def to_dict(self) -> dict[str, Any]:
        """Returns the statistics as JSON-able lists.

        Returns:
            Field name to a list of floats, in channel order; the range's two ends are ``None`` when the statistics
            state none, so a normaliser that never saw a dataset round-trips as the same object.
        """
        return {
            "observation_mean": self.observation_mean.tolist(),
            "observation_std": self.observation_std.tolist(),
            "action_mean": self.action_mean.tolist(),
            "action_std": self.action_std.tolist(),
            "action_low": None if self.action_low is None else self.action_low.tolist(),
            "action_high": None if self.action_high is None else self.action_high.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Normalizer":
        """Rebuilds a normaliser from :meth:`to_dict` output.

        Args:
            payload: The stored statistics.

        Returns:
            The normaliser.

        Raises:
            ValueError: If a field is missing or the four lists disagree about a dimension.
        """
        missing = [key for key in ("observation_mean", "observation_std", "action_mean", "action_std") if key not in payload]
        if missing:
            raise ValueError(f"normalisation statistics are missing {missing}")
        observation_mean = torch.tensor(list(payload["observation_mean"]), dtype=torch.float32)
        observation_std = torch.tensor(list(payload["observation_std"]), dtype=torch.float32)
        action_mean = torch.tensor(list(payload["action_mean"]), dtype=torch.float32)
        action_std = torch.tensor(list(payload["action_std"]), dtype=torch.float32)
        if observation_mean.shape != observation_std.shape:
            raise ValueError(
                f"the observation's mean is {tuple(observation_mean.shape)} and its deviation "
                f"{tuple(observation_std.shape)}"
            )
        if action_mean.shape != action_std.shape:
            raise ValueError(
                f"the action's mean is {tuple(action_mean.shape)} and its deviation {tuple(action_std.shape)}"
            )
        # A checkpoint written before the range existed says nothing about it, and `None` is that statement: the model
        # is still loadable, and one that has to bound its own estimate refuses by name rather than inventing a span.
        low = payload.get("action_low")
        high = payload.get("action_high")
        return cls(
            observation_mean,
            observation_std,
            action_mean,
            action_std,
            None if low is None else torch.tensor(list(low), dtype=torch.float32),
            None if high is None else torch.tensor(list(high), dtype=torch.float32),
        )
