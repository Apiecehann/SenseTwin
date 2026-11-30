"""What every model policy does, around whatever network it is.

ACT (:mod:`policy.act`) and Diffusion Policy (:mod:`policy.diffusion`) are different networks with different losses, and
everything *else* about them is the same: the observation groups they were built for and the channels they read, the
normalisation statistics they were trained with, the sensed groups whose arrays they read (cameras today, and whatever
else a task publishes — §12), one ``act`` that answers a chunk without recording a gradient, and one ``reset`` that has
no per-environment state to drop. That is this class, so the parts of a policy that are easy to get subtly wrong exist
once rather than once per model: the order the declared groups' rows are concatenated in, the width check against the
architecture, and the fact that a group's arrays reach the model in the renderer's layout and are prepared by the
encoder that reads them.

It is **not a contract**: the contracts are :class:`policy.interfaces.ModelPolicy` (what a controller drives) and
:class:`policy.interfaces.TrainablePolicy` (what the loop fits), and a model that satisfies them without subclassing this
is still a model. A subclass supplies the network (``self.model``) and its own ``forward``; the base does the rest, so the
two models' ``act`` and ``reset`` are the same code.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from torch import nn

from sensetwin.learning.policies.encoders import SensorsCfg
from sensetwin.learning.policies.interfaces import PolicyConfig, observation_vector
from sensetwin.learning.policies.normalize import Normalizer

__all__ = ["ModelPolicyBase"]


class ModelPolicyBase(nn.Module):
    """The bookkeeping a model policy does around its network.

    Args:
        config: The architecture's shape. Four things are read off it: what it reads (``observation_dim`` and the
            sensed inputs of :meth:`policy.interfaces.PolicyConfig.sensors`), and what it answers (``action_dim``,
            ``chunk_size``).
        normalizer: The statistics the model's inputs and outputs are in.
        groups: Observation groups the model is handed, in the order their channels are concatenated. The order is what
            its input dimensions mean, so it is part of the model's identity and travels in the checkpoint.
        observation_names: Channel names the model was trained on, in column order, for the record and for a mistaken
            selection to be visible.
        action_names: Channel names it answers, in column order.
        metadata: Anything else worth carrying with the weights - the checkpoint's own provenance.
        space: The coordinate space the dataset it was trained on expressed its actions in - ``"joint"`` or ``"ee"``,
            from that dataset's own record; empty for a model that does not say.
        representation: How those actions were anchored - ``"absolute"``, ``"relative"`` or ``"delta"``; empty for a
            model that does not say.

    Raises:
        ValueError: If the normaliser's widths are not the architecture's, or the group list is empty. A checkpoint that
            disagrees with itself is not loadable, and a model handed no group has no input to read.
    """

    MODEL_NAME: str = ""
    """The word this model is built and stored under (:data:`policy.registry.MODEL_POLICIES`) [-].

    A policy declares it, a checkpoint is written with it, and :func:`policy.checkpoint.load_policy` builds the model the
    file names rather than the one that existed when the format was written.
    """

    DIAGNOSTICS: tuple[str, ...] = ()
    """The diagnostics this model can answer [-], from :data:`runtime.diagnostics.DIAGNOSTIC_NAMES`.

    A model that keeps nothing an analysis can read says so by saying nothing. ACT declares ``attention`` — its decoder's
    cross-attention weights are the split a run can record — and Diffusion Policy declares none, because its condition is
    mixed in by FiLM rather than by attention. What a run reads *by default* is narrowed by this declaration and asking
    for a signal the model does not have is still refused by name (`runtime.diagnostics`), so "this model has no
    attention" is a fact in one place rather than a zero-width channel in every recording.
    """

    def __init__(
        self,
        config: PolicyConfig,
        normalizer: Normalizer,
        *,
        groups: Sequence[str] = ("policy",),
        observation_names: Sequence[str] = (),
        action_names: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        space: str = "",
        representation: str = "",
    ) -> None:
        super().__init__()
        if normalizer.observation_dim != config.observation_dim:
            raise ValueError(
                f"the model takes {config.observation_dim} observation channels and the normaliser knows "
                f"{normalizer.observation_dim}; a checkpoint that disagrees with itself is not loadable"
            )
        if normalizer.action_dim != config.action_dim:
            raise ValueError(
                f"the model answers {config.action_dim} action channels and the normaliser knows "
                f"{normalizer.action_dim}"
            )
        self._config = config
        self.normalizer = normalizer
        self.groups: tuple[str, ...] = tuple(str(name) for name in groups)
        if not self.groups:
            raise ValueError("a model policy is handed at least one observation group; the group list is its input")
        self.observation_names: tuple[str, ...] = tuple(str(name) for name in observation_names)
        self.action_names: tuple[str, ...] = tuple(str(name) for name in action_names)
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.space: str = str(space)
        """The space this model's answers are written in, from the dataset it was trained on [].

        Not decoration and not a shape: the same 8 numbers mean a resolved joint target in the ``joint`` space and a
        tool pose in the ``ee`` one, and the environment's action channel is neither — it is the term's own coding of
        one of them. A controller serving this model needs to know which, and nothing in the weights says
        (``policy.actions``). Empty for a model that does not say, which is served verbatim.
        """
        self.representation: str = str(representation)
        """How those answers are anchored — ``absolute``, ``relative`` or ``delta`` — from the same record []."""

    # ------------------------------------------------------------------ the shape of the model

    @property
    def config(self) -> PolicyConfig:
        """The configuration the model was built from, which is what a checkpoint stores [-]. """
        return self._config

    @property
    def chunk_size(self) -> int:
        """Actions the model answers per call [-].

        The horizon the runtime replays: a chunk is answered in full and stepped one row per control step, so this is
        also the replanning rate (``policy.adapter.ModelController``).
        """
        return int(self._config.chunk_size)

    @property
    def sensors(self) -> SensorsCfg:
        """The sensor side of the configuration: the sensed inputs this model reads, and what reads each one [-]. """
        return self._config.sensors

    @property
    def sensor_groups(self) -> tuple[str, ...]:
        """The observation groups this model reads as sensed arrays, in the order its inputs are indexed [-].

        Empty for a model that reads no array at all — a state-only model, whose input is the observation vector and
        nothing else. A model reading one group today is the ordinary case; a second one is
        :attr:`policy.encoders.SensorsCfg.encoders`' business and does not change this answer's shape.
        """
        return tuple(self.sensors.sensor_groups())

    @property
    def cameras(self) -> tuple[str, ...]:
        """The camera view names this model reads frames of, in its camera axis' order [-]; empty for a model with none.

        Exposed here so that a caller holding a *model* does not have to know the architecture: a controller that has to
        find the frames and hand them over asks what the model reads, and an environment's camera group is checked
        against this rather than the two being assumed to agree.
        """
        return tuple(self.sensors.cameras)

    def sensor_channels(self, group: str) -> int:
        """Channels per element in the array this model reads from one observation group [-]; zero for a group it skips.

        Per group, because the groups need not agree: a camera's frames carry three per pixel and a tactile pad would
        carry whatever its task publishes. Read by the controller that reshapes the environment's row into arrays
        (:meth:`policy.adapter.ModelController.sensed`), so that the reshape and the encoder agree on where the channel
        axis is without either of them assuming three.
        """
        return int(self.sensors.channels(group))

    # ------------------------------------------------------------------ the input, and the chunk

    def observation_tensor(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Returns the declared groups concatenated into one vector.

        Args:
            observation: Group name to a ``(batch, dim)`` tensor, as the runtime hands them over.

        Returns:
            ``(batch, observation_dim)`` on the model's device.

        Raises:
            ValueError: If a declared group is missing, or the assembled width is not the one the model was built for.
        """
        return observation_vector(
            observation,
            groups=self.groups,
            width=int(self.config.observation_dim),
            device=self.normalizer.observation_mean.device,
            trained=self.observation_names,
        )

    def act(
        self, observation: Mapping[str, torch.Tensor], sensed: Mapping[str, torch.Tensor] | None = None
    ) -> torch.Tensor:
        """Returns the action chunk for one batch of observations.

        Satisfies :class:`policy.interfaces.ModelPolicy`. Inference is not tracked for gradients and runs in evaluation
        mode, so a call is a function of its observation and of nothing the model happened to be doing — which is what
        makes an evaluation reproducible.

        Args:
            observation: Group name to a ``(batch, dim)`` tensor.
            sensed: Observation group name to that group's array, in the renderer's layout
                ``(batch, inputs, height, width, channels)`` and prepared by each input's own encoder — when the
                configuration reads sensed groups at all. One entry per group in :attr:`sensor_groups`.

        Returns:
            ``(batch, chunk_size, action_dim)`` in the environment's units.
        """
        was_training = self.training
        self.eval()
        with torch.no_grad():
            answer = self(observation, sensed=sensed)
        if was_training:
            self.train()
        assert isinstance(answer, torch.Tensor)
        return answer

    def reset(self, env_ids: Any = None) -> None:
        """Does nothing: this model keeps no per-environment state.

        Args:
            env_ids: Indices of the reset environments; ignored.
        """
