"""The model's chunk, expressed in the action channel the environment reads.

A model is trained on a **dataset's** actions, so what it answers is written in the dataset's space — and a dataset's
action vector is not an environment's action channel. For the two spaces and three representations `docs/10-export`
defines, the difference is one map:

* the **joint** space's arm block is the *resolved* joint target in radians — what the action term wrote to the
  articulation, which is not the raw channel: the term is ``JointPositionAction(scale=0.5,
  use_default_offset=True)``, so its channel reads ``target = offset + scale * a`` and a controller whose answer is a
  target has to undo that (:meth:`tasks.env.ManipulationTaskEnv.arm_channel_actions`);
* the **joint** space's gripper block is a ``COMMAND`` channel, which *is* its channel — the same number travels both
  ways, so nothing is undone;
* the **End-Effector** space's action is a tool pose, and an arm channel commands joint angles, so serving one needs
  the task's inverse kinematics. That is a layer this seam does not have, and :func:`in_channel` refuses it by name
  rather than serving a pose into a joint channel;
* a **relative** or **delta** representation is an offset rather than a target, and turning one into a target needs the
  state it was anchored on. The training path refuses to build such a model at all (`tools/train_task.py`), so a
  checkpoint cannot carry one; a chunk arriving with one is refused here rather than decoded against a guess.

**Which map applies is the dataset's business, not the environment's**, and that is why the space and the
representation are arguments: a checkpoint records them (``CheckpointIdentity``), and a policy that answers joint
targets on one task and end-effector poses on another must not be served by the same arithmetic. A model that says
nothing about its space is served **verbatim** — that is what the runtime's own controllers emit, and it is the only
reading available for a model built by hand rather than loaded from a checkpoint.

Nothing here is a second implementation of the term's arithmetic: the map itself is the environment's
(:meth:`~tasks.env.ManipulationTaskEnv.arm_channel_actions`, which reads the articulation's own default pose and the
configured scale), exactly as the scripted expert reads it. This module decides *whether* a map applies.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = ["JOINT", "in_channel"]

JOINT: str = "joint"
"""The space whose arm channels are resolved joint targets [rad] — the one :func:`in_channel` can serve."""


def in_channel(
    chunk: torch.Tensor,
    env: Any,
    *,
    space: str = "",
    representation: str = "",
) -> torch.Tensor:
    """Returns a model's chunk as the action channel the environment's terms read.

    Args:
        chunk: ``(num_envs, chunk_size, action_dim)`` in the dataset's own units, or a single ``(num_envs,
            action_dim)`` row.
        env: The environment it is about to be written to.
        space: The space the model was trained in — ``"joint"`` or ``"ee"`` from the checkpoint's identity; empty for
            a model that does not say, which is served verbatim.
        representation: How that dataset's actions were anchored — ``"absolute"``, ``"relative"`` or ``"delta"``;
            empty is read as ``"absolute"``, which is the only one a training run can produce.

    Returns:
        The same shape, on the same device, in the action vector's units.

    Raises:
        ValueError: If the space or the representation is one this seam cannot express as a channel, naming which and
            where the conversion would come from; or if the space is ``"joint"`` and the environment does not declare
            what its arm channel means.
    """
    if not space:
        return chunk
    if representation and representation != "absolute":
        raise ValueError(
            f"this model's actions are in the {representation!r} representation and this controller serves "
            f"*absolute* ones: a relative action is an offset from the state at the start of its chunk and a delta "
            f"one is an offset from the previous action, so either needs the reference it was anchored on "
            f"(docs/10-export §4). The training path builds only absolute datasets "
            f"(tools/train_task.py), so a checkpoint carrying another representation is one nothing here can serve"
        )
    if space != JOINT:
        raise ValueError(
            f"this model's actions are in the {space!r} space and this controller serves a joint action channel: the "
            f"End-Effector space's action is a tool pose and the arm term commands joint angles, so the conversion is "
            f"the task's inverse kinematics, which this seam does not have (docs/10-export §3)"
        )
    convert = getattr(env, "arm_channel_actions", None)
    if not callable(convert):
        raise ValueError(
            f"this model answers resolved joint targets and this environment does not say what its arm channel "
            f"means; the coding is the action term's (scale and the articulation's default pose), so the environment "
            f"says it in arm_channel_actions (tasks.env.ManipulationTaskEnv)"
        )
    spec = getattr(env, "spec", None)
    action = getattr(spec, "action", None)
    arm_dim = int(getattr(action, "arm_dim", 0))
    if arm_dim < 1:
        raise ValueError(
            f"this model answers resolved joint targets and this task's spec declares no arm channels "
            f"(ActionSpec.arm_dim is {arm_dim}); which of the chunk's channels are targets and which are commands is "
            f"what the spec's widths say (docs/10-export §3)"
        )
    if int(chunk.shape[-1]) < arm_dim:
        raise ValueError(
            f"the chunk is {int(chunk.shape[-1])} channel(s) wide and this task's arm block is {arm_dim} of them; a "
            f"chunk narrower than the arm block is not a model trained on this task's action vector"
        )
    converted = chunk.clone()
    converted[..., :arm_dim] = convert(chunk[..., :arm_dim])
    return converted
