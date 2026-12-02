"""What a model policy is: an observation in, an action chunk out.

A **policy** in this repository is a model — ACT, pi0.5, a VLA — and this module is its contract, stated as the smallest
thing a checkpoint has to satisfy to be runnable at all. What a model *is* otherwise (its weights, its framework, how it
was trained) is deliberately not here: the study's independent variable is the **observation set**, so the one thing the
contract does fix is that a model is handed an observation keyed by name, and the names are chosen by the caller.

Two shapes are load-bearing:

* the observation is a mapping from a **task-spec group name** to a ``(num_envs, dim)`` tensor on the environment's
  device. Naming the group is what lets one model be trained on ``{"policy"}`` and another on
  ``{"policy", "privileged"}`` without either knowing anything about the task;
* the action is a **chunk**, ``(num_envs, chunk_size, action_dim)``, where ``chunk_size`` is how many control steps the
  model speaks for. A single-step model is a chunk of one rather than a special case, and :func:`as_action_chunk` is
  what makes that true instead of a convention: it promotes ``(num_envs, action_dim)`` to a one-row chunk and refuses
  anything else by name.

A chunk has two horizons. The model predicts ``M`` steps; the runtime executes
the first ``N`` and then asks again. ``N`` defaults to ``ceil(M / 2)``;
``N = M`` is complete open-loop replay, and ``N = 1`` replans every step.
:class:`policy.adapter.ModelController` performs inference and delegate chunk
consumption to :class:`policy.chunk_execution.ActionPrefixExecutor`.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import torch

from sensetwin.learning.policies.encoders import SensorsCfg

__all__ = ["ModelPolicy", "PolicyConfig", "TrainablePolicy", "as_action_chunk", "observation_vector"]


@runtime_checkable
class ModelPolicy(Protocol):
    """Maps an environment's observation groups to an action chunk.

    A model that reads **sensed arrays** is one with a non-empty :attr:`policy.encoders.SensorsCfg.sensor_groups` (ACT:
    its ``config.sensors``) whose ``act`` also accepts a ``sensed`` keyword:
    :class:`~policy.adapter.ModelController` hands arrays to exactly those models and never passes the keyword to a
    state-only one, so the group list is what says whether the keyword exists rather than every model having to accept
    one it ignores. The arrays arrive in the **renderer's own layout** — ``(num_envs, inputs, height, width, channels)``,
    bytes or floats in ``[0, 1]`` — because preparing them is the job of the encoder that reads them
    (:mod:`policy.encoders`): the resize and the normalisation belong to the weights they describe, and a caller that
    converted them would be a second answer to what a frame becomes.
    """

    def act(self, observation: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Returns the action chunk for one batch of observations.

        Args:
            observation: Group name to a ``(num_envs, dim)`` tensor on the environment's device.

        Returns:
            A ``(num_envs, chunk_size, action_dim)`` tensor; ``chunk_size`` may be ``1``.
        """
        ...

    def reset(self, env_ids: Any = None) -> None:
        """Notifies the model that environments were reset.

        A model with per-environment state (a recurrent core, a running normalization) has to drop it for exactly the
        environments named, because the runtime resets a *slice* of the batch.

        Args:
            env_ids: Indices of the reset environments, or ``None`` for all of them.
        """
        ...


class PolicyConfig(Protocol):
    """What a model's configuration has to say, whatever architecture it describes.

    Three numbers and a sensor side, because they are what the *model policy* around a network needs and what the
    checkpoint writes down: how wide the observation it reads is, how many action components it answers and over how many
    steps, and which sensed inputs it reads (:class:`policy.encoders.SensorsCfg`). The rest of a configuration - a
    transformer's widths, a U-Net's levels, a noise schedule - is that model's own, and a caller that had to know it in
    order to hand a model its input would be a caller that knows one architecture.

    :meth:`to_dict` is the same statement in the form a checkpoint stores, and every model's configuration is rebuilt
    from it by :func:`policy.checkpoint.load_policy` through :data:`policy.registry.MODEL_CONFIGS`.
    """

    observation_dim: int
    """Input observation channels the model was built for [-]."""

    action_dim: int
    """Action components the model answers [-]; the environment's own width."""

    chunk_size: int
    """Actions the model answers per call [-], which is the length of the chunk it is trained on."""

    sensors: SensorsCfg
    """The sensor side: the sensed inputs the model reads, and the encoder each one is read through.

    An attribute rather than a method, because it is one of the four things a configuration *states* and not something a
    caller computes: ACT keeps its four camera fields flat and answers this with a property, and a model whose inputs are
    a nested object stores the object itself. Either way a caller reads ``config.sensors`` — the camera views are
    ``config.sensors.cameras``, and a run reads ``config.sensors.sensor_groups()`` for every group it must fill
    (``docs/09-policy`` §12).
    """

    def to_dict(self) -> dict[str, Any]:
        """Returns the configuration as a JSON-able dictionary, for a checkpoint to carry."""
        ...


class TrainablePolicy(ModelPolicy, Protocol):
    """A model a training loop can fit: the policy protocol plus the loss it reports.

    The loop (:func:`policy.train.fit`) is one loop for every model, which it can only be if the *model* is what says
    what its loss is made of: it is handed the demonstrated chunk and answers a dictionary whose ``"loss"`` entry is the
    objective to back-propagate and whose other entries are the terms that objective is made of, reported beside it
    rather than folded into it. ACT answers ``l1`` and ``kl``, a diffusion policy answers the noise's ``mse``, and a
    caller that wants the number a run is judged by reads the term it names instead of a field that means one model's
    idea of it (`EpochReport.train_terms`).

    ``forward`` is called the way the fitting loop calls it — keyword arguments, the frames in the renderer's layout,
    ``actions``/``is_pad`` together or neither — and the module API beside it (``to``, ``parameters``, ``train``,
    ``eval``, ``state_dict``, ``load_state_dict``) is what the loop moves the model and keeps its best epoch with, so a
    model that is not an ``nn.Module`` is not one of these.
    """

    chunk_size: int
    """Actions the model answers per call [-], which is also the length of the chunk it is trained on."""

    config: PolicyConfig
    """The configuration the model was built from, which is what a checkpoint stores."""

    cameras: tuple[str, ...]
    """Camera view names the model reads frames of, in its camera axis' order [-]; empty for a model with none.

    Read here rather than off :attr:`config`, because a configuration states its sensor side in whatever form suits it
    (:class:`PolicyConfig`) and the model is the thing the loop hands the arrays to.
    """

    sensor_groups: tuple[str, ...]
    """Observation groups whose arrays the model reads, in the order its inputs are indexed [-]; empty for none.

    The general form of :attr:`cameras`: the camera group is one of these, and a model that also reads a tactile group
    names both. A loop that has one array per group in hand asks this before handing anything over.
    """

    def forward(
        self,
        observation: Mapping[str, torch.Tensor],
        sensed: Mapping[str, torch.Tensor] | None = None,
        actions: torch.Tensor | None = None,
        is_pad: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Returns the answered chunk without ``actions``, and the loss dictionary with them.

        Args:
            observation: Group name to a ``(batch, dim)`` tensor.
            sensed: Observation group name to that group's array, ``(batch, inputs, height, width, channels)`` in the
                renderer's layout, for exactly the groups in :attr:`sensor_groups`.
            actions: ``(batch, chunk_size, action_dim)`` demonstrated chunk, in the environment's units.
            is_pad: ``(batch, chunk_size)`` bool marking its padded tail; given with ``actions``.

        Returns:
            ``(batch, chunk_size, action_dim)``, or ``{"loss": scalar, ...}`` whose other entries are the terms the
            objective is made of.
        """
        ...


def as_action_chunk(actions: Any, *, num_envs: int, action_dim: int) -> torch.Tensor:
    """Returns ``actions`` as a ``(num_envs, chunk_size, action_dim)`` tensor, or raises.

    The promotion is the point: a model that answers one action per environment is stating a chunk of one, and a runtime
    that had to ask the model which case it is in would be a runtime that knows about models. A *shape error* is the
    case worth being loud about - a chunk with its axes transposed still steps the environment and still produces
    curves, and every number after it is wrong for a reason nothing downstream can see.

    Args:
        actions: What the model returned: ``(num_envs, action_dim)`` or ``(num_envs, chunk_size, action_dim)``.
        num_envs: Environments the batch holds [-]. Must be positive.
        action_dim: Action components the environment takes [-]. Must be positive.

    Returns:
        The same actions, with a middle axis of ``1`` inserted when the model answered a single step.

    Raises:
        ValueError: If the result is not a batch of ``num_envs`` rows with ``action_dim`` components per action, naming
            both what arrived and what was expected.
    """
    if num_envs < 1 or action_dim < 1:
        raise ValueError(
            f"a batch has at least one environment and one action component, got {num_envs} and {action_dim}"
        )
    tensor = actions if isinstance(actions, torch.Tensor) else torch.as_tensor(actions)
    arrived = tuple(tensor.shape)
    if tensor.ndim == 2:
        tensor = tensor[:, None, :]
    elif tensor.ndim != 3:
        raise ValueError(
            f"a model returns (num_envs, action_dim) or (num_envs, chunk_size, action_dim); got {arrived}"
        )
    shape = tuple(tensor.shape)
    if shape[0] != num_envs or shape[2] != action_dim:
        raise ValueError(
            f"a model's chunk must be ({num_envs}, chunk_size, {action_dim}) for this environment; got {arrived}"
        )
    if shape[1] < 1:
        raise ValueError(f"a chunk holds at least one action; got {arrived}")
    return tensor


def observation_vector(
    observation: Mapping[str, torch.Tensor],
    *,
    groups: Sequence[str],
    width: int,
    device: torch.device,
    trained: Sequence[str] = (),
) -> torch.Tensor:
    """Returns the declared groups concatenated into one vector, or raises.

    The one place a model's input is assembled, because the two things that can be wrong with it are the same for every
    model and neither is a shape: a group the model was built for that the observation does not carry, and a *width*
    that is not the one the architecture takes. The second is the quiet one - a row of the right total width assembled
    from the wrong groups is a different function that trains and evaluates happily - so the refusal names the channels
    the model was trained on as well as both widths.

    Nothing here is normalised and nothing is on a device of its own: the vector is built where the model's own
    statistics live and in the units the demonstrations were recorded in, and normalising it is the model's business
    (:class:`policy.normalize.Normalizer`).

    Args:
        observation: Group name to a ``(batch, dim)`` tensor, as the runtime hands them over.
        groups: The group names the model reads, in the order its input channels are in.
        width: Observation channels the model was built for [-].
        device: Where the model's weights are; the vector is built there.
        trained: The channel names the model was trained on, for the refusal's message only.

    Returns:
        ``(batch, width)`` float32 on ``device``.

    Raises:
        ValueError: If a declared group is missing, or the assembled width is not the model's own — each naming what it
            found.
    """
    missing = [name for name in groups if name not in observation]
    if missing:
        raise ValueError(
            f"the model reads the groups {list(groups)} and the observation is missing {missing}; it holds "
            f"{sorted(observation)}"
        )
    parts = [observation[name].detach().to(device=device, dtype=torch.float32) for name in groups]
    stacked = torch.cat(parts, dim=-1)
    if int(stacked.shape[-1]) != int(width):
        raise ValueError(
            f"the model was built for {width} observation channels and the declared groups hold "
            f"{int(stacked.shape[-1])}; it was trained on {list(trained) or 'a wider group'}"
        )
    return stacked
