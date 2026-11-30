"""Presents a model policy to the runtime as a controller.

A model speaks observations and answers with a chunk; a run hands a controller an environment and takes one action per
control step. This is the only place the two vocabularies meet, and it is deliberately thin:

* the **observation groups** are declared by the caller, not discovered from the environment, because which groups a
  model is handed is this study's independent variable. A model trained on ``{"policy"}`` must not quietly be handed
  ``"privileged"`` as well, so the list is an argument here and an unknown name fails before the model runs;
* the **camera frames** are the environment's own camera group, reshaped by what that group declares and handed to the
  model in the renderer's own layout for each camera's encoder to prepare (:mod:`policy.encoders`) as the sensed group
  ``"camera"``. The model's cameras are a **selection by name** from the views the run observes, so a run may render more
  views than a model reads — a model whose file says ``sensors.cameras: [wrist]`` on a two-camera collection is the
  ordinary case —
  while a view the run does not render is refused rather than filled in. A model that reads pictures reads them from the
  observation surface rather than from a second read of the sensors, so nothing can render twice or drift apart;
* the **chunk** is replayed open loop. The model is asked again when its own chunk runs out, so the replanning rate is
  the model's horizon rather than a scheduler that lives here, and the row emitted on a control step is the row the
  model asked for on that step of its plan — **converted into the environment's action channel** first, because a model
  answers in the dataset's units and a channel is the action term's own coding of them (:mod:`policy.actions`);
* a **reset marks only the environments it names**. An episode ends on a different step per environment, so the runtime
  resets a slice of the batch; a chunk computed before that reset describes a layout that no longer exists, while the
  other environments' chunks are still valid. Replanning the whole batch would be correct and wasteful, and replanning
  none of it would step a reset environment with an action from before its reset.

The model is always asked for the **whole batch** and only the stale rows are kept, which is the same bargain
:mod:`runtime.instance` makes: the runtime calls a controller for the whole batch and slices, because a vectorised
function with per-environment state cannot influence environments it does not own.

The class is assembled from one mixin: the observation side — which groups a model is handed and how a run's row is
narrowed to the channels the model was trained on — is
:class:`policy.adapter_observations._ObservationsMixin`, while this module keeps the controller's identity, the chunk
queue and everything a run steps it with. The mixin reads the attributes ``__init__`` here sets and imports this module
not at all.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from sensetwin.learning.policies.actions import in_channel
from sensetwin.learning.policies.encoders import CAMERA_GROUP
from sensetwin.learning.policies.interfaces import ModelPolicy, as_action_chunk
from sensetwin.envs.spec import ObservationKind, observation_channel_names

__all__ = ["ModelController"]

from sensetwin.learning.policies.adapter_observations import _ObservationsMixin


class ModelController(_ObservationsMixin):
    """Drives an environment with a model policy.

    Satisfies :class:`control.base.Controller`, which is what lets a model be a run's ``controller`` without the runtime
    learning anything about models. It is not declared as a subclass: the protocol is structural, and a test asserts the
    conformance rather than an import asserting it.

    Args:
        model: The model; anything with ``act`` and ``reset`` satisfies :class:`policy.interfaces.ModelPolicy`.
        groups: Observation groups to hand the model, in order. Must not be empty.

    Attributes:
        plans: How many times the model has been asked for a chunk, i.e. the forward passes this run cost.
        chunk_size: Control steps the model speaks for, or ``None`` before its first prediction.
        groups: The observation groups, in the order they are passed to the model.
        resets_per_environment: Always true. A chunk is per environment, so the runtime may tell this controller about a
            *slice* of resets and only that slice's queue is dropped. A controller that can only restart wholesale -
            the scripted expert's phase plan is one - leaves this unset, and the runtime then only resets it when the
            whole batch turns over. See :mod:`control.base`.
    """

    def __init__(
        self,
        model: ModelPolicy,
        *,
        groups: Sequence[str] = ("policy",),
        cameras: Sequence[str] | None = None,
    ) -> None:
        self.model = model
        self.groups: tuple[str, ...] = tuple(str(name) for name in groups)
        if not self.groups:
            raise ValueError(
                "a model policy has to be handed at least one observation group: the group list is the study's "
                "independent variable and cannot be left to the environment"
            )
        self.cameras: tuple[str, ...] = tuple(
            str(name) for name in (getattr(model, "cameras", ()) if cameras is None else cameras)
        )
        """Camera views the model reads frames of, in its camera axis' order [-]; empty for a model that reads none.

        Read off the model unless the caller says otherwise, for the same reason the groups are declared rather than
        discovered: which pictures a model is handed is half of what it was trained on, and a controller that guessed
        would be a controller that can hand a model the wrong camera with a tensor of the right shape.
        """
        self.sensor_groups: tuple[str, ...] = tuple(str(name) for name in getattr(model, "sensor_groups", ()))
        """Observation groups whose arrays the model reads [-]; empty for a model that reads none.

        The general form of :attr:`cameras`: the camera group is one of these and another sensed group would be another
        (:meth:`sensed`), so a controller asks this before it looks for anything to hand over.
        """
        self.resets_per_environment = True
        self.plans = 0
        self.chunk_size: int | None = None
        self._queue: torch.Tensor | None = None
        self._cursor: torch.Tensor | None = None
        self._layout: tuple[Any, dict[str, int]] | None = None
        """The environment whose observation layout was read, and that layout: channel name to column.

        Read once per environment rather than once per step (``_published``), because it is a property of a built scene
        and a wave steps it hundreds of times.
        """

    # ------------------------------------------------------------------ acting

    def act(self, env: Any) -> torch.Tensor:
        """Emits the next control step's action, asking the model again when its chunk has run out.

        The row the model answered is in the **dataset's** units and the row the environment reads is its action
        term's own channel, which for a joint-space dataset is the term's *coding* of the target
        (``target = offset + scale * a``) and not the target. The conversion happens here, on the row being emitted,
        and not on the chunk being recorded: what the queue holds - and what ``plan`` reports - is what the model
        answered, because that is the thing an evaluation of a *model* is about (`policy.actions`).

        Args:
            env: The environment.

        Returns:
            A ``(num_envs, action_dim)`` tensor on the environment's device, in the action vector's units.
        """
        self._drop_buffers_if_rebuilt(env)
        if self._queue is None:
            self._predict(env, None)
        assert self._queue is not None and self._cursor is not None and self.chunk_size is not None
        stale = self._cursor >= self.chunk_size
        if bool(stale.any()):
            self._predict(env, stale)
        rows = torch.arange(env.num_envs, device=self._cursor.device)
        action = self._queue[rows, self._cursor]
        self._cursor = self._cursor + 1
        return in_channel(
            action,
            env,
            space=str(getattr(self.model, "space", "")),
            representation=str(getattr(self.model, "representation", "")),
        )

    def reset(self, env_ids: Any = None) -> None:
        """Forwards the reset to the model and marks the named environments' chunks stale.

        Args:
            env_ids: Indices of the reset environments, or ``None`` for all of them.
        """
        self.model.reset(env_ids)
        if self._cursor is None or self.chunk_size is None:
            return
        if env_ids is None:
            self._cursor.fill_(self.chunk_size)
            return
        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.as_tensor(env_ids, dtype=torch.int64)
        self._cursor[env_ids.to(device=self._cursor.device)] = self.chunk_size

    # ------------------------------------------------------------------ the plan, and where it looked

    @property
    def capture_attention(self) -> bool:
        """Whether the model keeps its cross-attention weights [-].

        Off unless a run turns it on: the weights are the largest thing the decoder computes, so a run that does not
        record them should not pay for them (`runtime.diagnostics`).
        """
        return bool(getattr(self.model, "capture_attention", False))

    @capture_attention.setter
    def capture_attention(self, enabled: bool) -> None:
        if hasattr(self.model, "capture_attention"):
            self.model.capture_attention = bool(enabled)

    def attention_groups(self) -> tuple[str, ...]:
        """Returns the parts of the model's memory its attention can be split between.

        Empty for a model that does not expose any, which is what makes the 'attention' diagnostic refuse by name rather
        than record two zeros.

        Returns:
            Group names.
        """
        groups = getattr(self.model, "attention_groups", None)
        return tuple(groups()) if callable(groups) else ()

    def attention_shares(self) -> dict[str, float] | None:
        """Returns how much of the last chunk's attention each memory group took, or ``None`` before a prediction.

        Returns:
            Group name to its share [-].
        """
        shares = getattr(self.model, "attention_shares", None)
        return shares() if callable(shares) else None

    def plan(self, env_index: int = 0) -> torch.Tensor | None:
        """Returns the chunk one environment is replaying, as ``(chunk_size, action_dim)``.

        What the model *intended* at the step it was last asked, which is not the same as what the run did: one action
        per control step is taken from this and the rest is discarded when the chunk is refreshed. Nothing in the loop
        reads it — it is what `runtime.diagnostics` records so that an evaluation can be taken apart
        (``docs/11-recording`` §8).

        Args:
            env_index: Environment index [-].

        Returns:
            The chunk, or ``None`` before the first prediction.
        """
        if self._queue is None:
            return None
        return self._queue[int(env_index)]

    def plan_cursor(self, env_index: int = 0) -> int | None:
        """Returns how far into its chunk one environment is [control steps].

        ``0`` is the first action of a fresh chunk and ``chunk_size`` means the chunk is spent — which is what makes a
        recorded plan readable: the step the cursor drops back to zero is the step the model was asked again.

        Args:
            env_index: Environment index [-].

        Returns:
            The cursor, or ``None`` before the first prediction.
        """
        if self._cursor is None:
            return None
        return int(self._cursor[int(env_index)])

    # ------------------------------------------------------------------ internals

    def _predict(self, env: Any, rows: torch.Tensor | None) -> None:
        """Asks the model for a chunk and installs it for ``rows``, or for every environment when ``None``.

        A model that reads sensed groups is handed them as a ``sensed`` keyword and one that reads none is not handed the
        keyword at all (:meth:`sensed` returns ``None`` only for a model with no sensed group, whose ``act`` is the bare
        protocol signature), so the two kinds of model are one call site and the base protocol is unchanged for the first
        kind.

        Args:
            env: The environment.
            rows: ``(num_envs,)`` bool marking the environments whose chunk is being refreshed.

        Raises:
            ValueError: If the model answers a chunk of a different length than it answered before. A chunk length is a
                property of the model, and a queue that changed shape between plans would silently mis-index.
        """
        sensed = self.sensed(env)
        answer = (
            self.model.act(self.observation(env), sensed=sensed)
            if sensed is not None
            else self.model.act(self.observation(env))
        )
        chunk = as_action_chunk(
            answer,
            num_envs=int(env.num_envs),
            action_dim=int(env.action_manager.total_action_dim),
        ).to(device=env.device, dtype=torch.float32)
        if self._queue is None:
            self.chunk_size = int(chunk.shape[1])
            self._queue = torch.zeros_like(chunk)
            self._cursor = torch.zeros((int(env.num_envs),), dtype=torch.int64, device=env.device)
        elif int(chunk.shape[1]) != self.chunk_size:
            raise ValueError(
                f"the model answered a chunk of {int(chunk.shape[1])} steps after one of {self.chunk_size}; "
                f"a chunk length is a property of the model, not of a call"
            )
        if rows is None:
            self._queue.copy_(chunk)
            self._cursor.zero_()
        else:
            self._queue[rows] = chunk[rows]
            self._cursor[rows] = 0
        self.plans += 1

    def _drop_buffers_if_rebuilt(self, env: Any) -> None:
        """Drops the queue when the environment is a different width than the one the queue was sized for.

        A controller is built per wave (see :mod:`runtime.instance`), so this is a guard rather than a path: it is what
        stops a controller reused across two widths from emitting rows that belong to the first one.

        Args:
            env: The environment.
        """
        if self._cursor is not None and int(self._cursor.shape[0]) != int(env.num_envs):
            self._queue = None
            self._cursor = None
