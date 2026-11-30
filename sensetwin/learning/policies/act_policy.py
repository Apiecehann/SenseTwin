"""ACT as a model policy: observation groups in, a chunk of actions out, in the environment's units.

`ACTPolicy` is the seam the runtime uses — it normalises the observation and the answer
(:class:`policy.normalize.Normalizer`), and one ``forward`` both answers a chunk and, when it is handed a
demonstrated one, returns the training loss. What it shares with every other model policy is
:class:`policy.base.ModelPolicyBase`; what is here is ACT's network (:mod:`policy.act_network`) and its loss.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from sensetwin.learning.policies.act_config import ACTConfig
from sensetwin.learning.policies.act_loss import act_loss
from sensetwin.learning.policies.act_network import ACT
from sensetwin.learning.policies.base import ModelPolicyBase
from sensetwin.learning.policies.normalize import Normalizer


class ACTPolicy(ModelPolicyBase):
    """ACT as a model policy: an observation mapping in, a chunk of actions out, in the environment's units.

    Satisfies :class:`policy.interfaces.ModelPolicy` structurally, so
    :class:`~policy.adapter.ModelController` can step an environment with it, and it is an ``nn.Module`` so that the
    weights *and* the normalisation statistics move to a device together. What it shares with every other model policy —
    the groups it reads, the channels it was trained on, the cameras it reads frames of, and one ``act`` that answers a
    chunk without gradients — is :class:`policy.base.ModelPolicyBase`; what is here is ACT's network and its loss.

    Args:
        config: The architecture's shape.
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
            checkpoint load's (see :class:`ACT`).
    """

    MODEL_NAME = "act"
    DIAGNOSTICS = ("attention",)
    """ACT answers the ``attention`` diagnostic: a decoder layer's cross-attention weights are the split of its memory
    (:meth:`ACT.attention_shares`), kept only when a run asks for them."""

    def __init__(
        self,
        config: ACTConfig,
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
        self.model = ACT(config, load_pretrained=load_pretrained)

    @property
    def chunk_size(self) -> int:
        """Actions the model answers per call [-]. """
        return self.model.chunk_size

    @property
    def capture_attention(self) -> bool:
        """Whether the decoder keeps its cross-attention weights [-]. """
        return self.model.capture_attention

    @capture_attention.setter
    def capture_attention(self, enabled: bool) -> None:
        self.model.capture_attention = bool(enabled)

    def attention_groups(self) -> tuple[str, ...]:
        """Returns the parts of the decoder's memory a chunk's attention can be split between.

        Returns:
            Group names; see :meth:`ACT.attention_groups`.
        """
        return self.model.attention_groups()

    def attention_shares(self) -> dict[str, float] | None:
        """Returns how much of the last chunk's attention each memory group took, or ``None``.

        Returns:
            Group name to its share [-].
        """
        return self.model.attention_shares()

    def camera_attention(self) -> tuple[torch.Tensor, ...] | None:
        """Returns each camera's attention as a map over its own feature grid, or ``None``.

        Returns:
            One ``(batch, height, width)`` tensor per camera; see :meth:`ACT.camera_attention`.
        """
        return self.model.camera_attention()

    def forward(
        self,
        observation: Mapping[str, torch.Tensor],
        sensed: Mapping[str, torch.Tensor] | None = None,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Either answers a chunk (inference) or returns the training loss.

        One method for the two, as in the reference implementation: a policy that is handed a demonstrated chunk is
        being trained and a policy that is not is being asked, and the batch shapes already say which.

        Args:
            observation: Group name to a ``(batch, dim)`` tensor.
            sensed: Observation group name to that group's array — the camera group's frames are the one this ACT reads
                today, ``(batch, cameras, height, width, channels)``, the renderer's layout, prepared by each camera's
                own encoder.
            actions: ``(batch, chunk, action_dim)`` the demonstrated chunk, in the environment's units, to train on.
            is_pad: ``(batch, chunk)`` bool marking its padded tail; required with it.

        Returns:
            Without ``actions``: the ``(batch, chunk_size, action_dim)`` chunk, in the environment's units, from the
            last decoder layer. With them: ``{"loss", "l1", "kl"}``.

        Raises:
            ValueError: If a demonstrated chunk is not exactly ``chunk_size`` steps long. The cut is applied here, once,
            so that the encoder's actions, the loss's target and the mask are the same tensor slice - the bare model
            cuts its own copy, and a wrapper that let the two diverge would compare a ``chunk_size`` prediction against
            a target of the caller's length.
        """
        values = self.observation_tensor(observation)
        normalized = self.normalizer.normalize_observation(values)
        if actions is None:
            prediction, _, _ = self.model(normalized, sensed=sensed)
            return self.normalizer.denormalize_action(prediction[-1])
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
        prediction, _, (mu, logvar) = self.model(
            normalized, sensed=sensed, actions=normalized_actions, is_pad=is_pad
        )
        assert mu is not None and logvar is not None
        return act_loss(prediction, normalized_actions, is_pad, mu, logvar, kl_weight=self.config.kl_weight)
