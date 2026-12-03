"""A trained policy on disk: its weights, its shape, its statistics, and what it is allowed to be run on.

A weight file is a bag of tensors and nothing else, and that is exactly the problem this module exists to solve: the
same tensors mean different things depending on the architecture's widths, the order of the observation's groups, the
units the normaliser put them in, and the task whose layout they were recorded from. Loading a checkpoint whose
``spec_hash`` is not the environment's, or whose group list is not the one a run declared, produces a policy that runs,
emits actions of the right shape, and is wrong in a way no downstream number can show. So the checkpoint carries all
five and :func:`load_policy` checks them.

The first field is the **model**: ``"act"`` or ``"dp"``, the same word :data:`policy.registry.MODEL_POLICIES` declares.
A file that said only "here is a configuration and here are tensors" would have to be read with the one architecture
that existed when the format was written - which is what this module did while there was one - and the failure mode of
guessing is a policy built from another model's numbers, which either refuses loudly or, worse, fits. So the name is
written by :func:`policy.registry.model_name` and the loader builds what the file names
(:data:`policy.registry.MODEL_CONFIGS`, :data:`policy.registry.MODEL_BUILDERS`).

The one gate that is a *selection* rather than an equality is the camera list: a model trained on one camera of
a two-camera collection reads a view of a run that observes both, and the controller picks the model's views out of the
group by name (`policy.adapter.ModelController.sensed`). A camera the checkpoint reads that the run does not observe is
still a refusal — every camera's frames are the same shape, so the name is the only thing that says which view a model
is looking at.

::

    {
      "format": "osl.policy.checkpoint.v1",
      "model": "act",                                # which architecture the tensors belong to
      "config":      ACTConfig.to_dict(),            # the architecture's shape (DiffusionConfig for "dp")
      "normalizer":  Normalizer.to_dict(),           # the units, per channel
      "identity": {                                 # what it may be run on
        "spec_hash": "...", "task_id": "...", "groups": [...],
        "observation_names": [...], "action_names": [...],
        "space": "joint", "representation": "absolute", "chunk_size": 16, "fps": 30.0,
        "cameras": [...],                           # the model's own views, in its axis order
      },
      "dataset": {...},                             # where the demonstrations came from
      "training": {...},                            # the report: epochs, losses, settings
      "weights": {name: tensor}                     # the policy's state_dict()
    }

It is one file rather than a directory, because a policy and the facts that make it meaningful have to move together -
a ``.pt`` beside a ``.json`` is two files that can be separated by a copy, a rename or an upload, and the failure that
follows is silent. ``torch.save`` and ``torch.load`` are the whole of the machinery; the payload is a plain dictionary
so that it can be read by anything that can read a torch archive.

``weights_only=True`` is the default on load. A checkpoint is data, and a loader that can execute a pickled callable is
a loader that runs whatever the file says.

**A checkpoint with a pretrained encoder loads with no network.** The file carries *every* weight, the pretrained
body's included, so the architectures are built with random ones (`load_pretrained=False`) and the trained tensors are
installed over them. Fetching the pretrained weights at load time would be a download that is immediately overwritten,
and it would make an offline evaluation of an already-trained policy depend on the hub
(`policy.encoders.build_encoder`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from sensetwin.learning.policies.normalize import Normalizer
from sensetwin.learning.policies.registry import MODEL_BUILDERS, MODEL_CONFIGS, Policy, model_name

__all__ = [
    "FORMAT",
    "CheckpointIdentity",
    "CheckpointMismatch",
    "load_checkpoint",
    "load_policy",
    "save_checkpoint",
]

FORMAT = "osl.policy.checkpoint.v1"
"""What a checkpoint written by this module says it is [-]. Read on load, so a future format is a refusal rather than
a misinterpretation."""


class CheckpointMismatch(ValueError):
    """Raised when a checkpoint is asked to run somewhere its own record says it is not for.

    Attributes:
        field: Which part of the record disagrees.
        problem: What is wrong with it.
    """

    def __init__(self, field: str, problem: str) -> None:
        super().__init__(f"{field}: {problem}")
        self.field = field
        self.problem = problem


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    """What a checkpoint says about where it may be run.

    Attributes:
        spec_hash: The task spec's hash at recording time, or an empty string when the demonstrations did not carry one.
        task_id: Registered task id the demonstrations came from.
        groups: Observation groups the model reads, in the order its input channels are in.
        observation_names: Channel names it was trained on, in column order.
        action_names: Channel names it answers, in column order.
        space: Coordinate space the actions are in.
        representation: How the actions are anchored.
        chunk_size: Actions per prediction [-].
        fps: Control rate of the demonstrations [Hz].
        cameras: Camera names the model reads frames of, in its image axis' order [-]; empty for a state-only model.
    """

    spec_hash: str = ""
    task_id: str = ""
    groups: tuple[str, ...] = ()
    observation_names: tuple[str, ...] = ()
    action_names: tuple[str, ...] = ()
    space: str = ""
    representation: str = ""
    chunk_size: int = 0
    fps: float = 0.0
    cameras: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Returns the identity as a JSON-able dictionary.

        Returns:
            One entry per field, with the name lists as lists.
        """
        return {
            "spec_hash": self.spec_hash,
            "task_id": self.task_id,
            "groups": list(self.groups),
            "observation_names": list(self.observation_names),
            "action_names": list(self.action_names),
            "space": self.space,
            "representation": self.representation,
            "chunk_size": int(self.chunk_size),
            "fps": float(self.fps),
            "cameras": list(self.cameras),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CheckpointIdentity":
        """Rebuilds an identity from :meth:`to_dict` output.

        Args:
            payload: The stored identity.

        Returns:
            The identity, with anything absent left at its default - a checkpoint's identity is a record, and an older
            one that says less is readable rather than unloadable.
        """
        return cls(
            spec_hash=str(payload.get("spec_hash", "")),
            task_id=str(payload.get("task_id", "")),
            groups=tuple(str(name) for name in payload.get("groups", ())),
            observation_names=tuple(str(name) for name in payload.get("observation_names", ())),
            action_names=tuple(str(name) for name in payload.get("action_names", ())),
            space=str(payload.get("space", "")),
            representation=str(payload.get("representation", "")),
            chunk_size=int(payload.get("chunk_size", 0)),
            fps=float(payload.get("fps", 0.0)),
            cameras=tuple(str(name) for name in payload.get("cameras", ())),
        )


def save_checkpoint(
    path: str | Path,
    policy: Policy,
    *,
    identity: CheckpointIdentity | Mapping[str, Any] | None = None,
    dataset: Mapping[str, Any] | None = None,
    training: Mapping[str, Any] | None = None,
    weights: Mapping[str, torch.Tensor] | None = None,
) -> Path:
    """Writes a policy and everything that makes it meaningful into one file.

    Args:
        path: Where to write it; parent directories are created.
        policy: The policy to save. It declares which model it is (:attr:`policy.base.ModelPolicyBase.MODEL_NAME`), and
            that word is what a loader builds from the file.
        identity: What it may be run on, from :class:`CheckpointIdentity` or its stored form.
        dataset: Where the demonstrations came from.
        training: The training report, as a JSON-able dictionary.
        weights: The parameters to write, or ``None`` for the policy's own. A loop that keeps two epochs' weights
            (:func:`policy.train.fit`'s ``snapshot``) writes the one it did not leave in the policy through this,
            rather than mutating a policy whose report already names the other epoch as the best.

    Returns:
        The path written.

    Raises:
        ValueError: If the policy declares no model name, which would be a file a loader has to guess at
            (:func:`policy.registry.model_name`).
    """
    if isinstance(identity, Mapping):
        record = CheckpointIdentity.from_dict(identity)
    else:
        record = identity if identity is not None else CheckpointIdentity()
    name = model_name(policy)
    if name not in MODEL_BUILDERS:
        raise ValueError(
            f"{name!r} is served remotely and has no local checkpoint; "
            "only locally trainable policies can be saved"
        )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    parameters = policy.state_dict() if weights is None else weights
    torch.save(
        {
            "format": FORMAT,
            "model": name,
            "config": policy.config.to_dict(),
            "normalizer": policy.normalizer.to_dict(),
            "identity": record.to_dict(),
            "dataset": dict(dataset or {}),
            "training": dict(training or {}),
            "groups": list(policy.groups),
            "observation_names": list(policy.observation_names),
            "action_names": list(policy.action_names),
            "metadata": dict(policy.metadata),
            "weights": {name: value.detach().cpu() for name, value in parameters.items()},
        },
        target,
    )
    return target


def load_checkpoint(path: str | Path, *, weights_only: bool = True) -> dict[str, Any]:
    """Reads a checkpoint's payload without building a model.

    What a tool wants before it decides whether to load the weights at all: the identity, the architecture's shape and
    the training report are all in here, and none of them needs a model or a device.

    Args:
        path: The file.
        weights_only: Whether to refuse a payload containing anything but tensors and plain data. On by default.

    Returns:
        The payload.

    Raises:
        CheckpointMismatch: If the file is not a policy checkpoint this module wrote, or is a newer format.
    """
    target = Path(path)
    if not target.exists():
        raise CheckpointMismatch("path", f"{target} does not exist")
    payload = torch.load(target, map_location="cpu", weights_only=weights_only)
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise CheckpointMismatch(
            "format",
            f"{target} is not a {FORMAT} checkpoint; it says {payload.get('format') if isinstance(payload, dict) else type(payload).__name__}",
        )
    missing = [key for key in ("config", "normalizer", "weights") if key not in payload]
    if missing:
        raise CheckpointMismatch("format", f"{target} is missing {missing}")
    return payload


def identity_of(payload: Mapping[str, Any]) -> CheckpointIdentity:
    """Returns the identity a payload records.

    Args:
        payload: A loaded checkpoint.

    Returns:
        The identity, with the group list taken from the payload's own copy when the identity does not carry one.
    """
    record = CheckpointIdentity.from_dict(payload.get("identity", {}))
    if not record.groups:
        record = CheckpointIdentity.from_dict({**record.to_dict(), "groups": list(payload.get("groups", ()))})
    return record


def load_policy(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    spec_hash: str | None = None,
    groups: Sequence[str] | None = None,
    cameras: Sequence[str] | None = None,
) -> Policy:
    """Builds the policy a checkpoint describes, and checks it against where it is about to run.

    Args:
        path: The file.
        device: Where to put the weights.
        spec_hash: The task's spec hash, when the caller knows it. A checkpoint recorded against a different one is
            refused: the task's own MDP, success predicate and observation terms are in that hash, and a policy trained
            on the old ones is a policy for a different task.
        groups: The observation groups the caller is about to hand it. A different set is refused, because the group
            list is what the input channels *mean* - a model given two groups when it was trained on one is being
            handed a different vector of the same width, which no shape check would catch.
        cameras: The cameras the caller is about to hand it frames of, when it observes any. The checkpoint's own list
            has to be a **selection from** it rather than the same list: a run that observes more views than the model
            reads is handing it a group to pick its own out of, by name, and that is what a model whose sheet says
            ``sensors.cameras: [wrist]`` on a two-camera collection is. A camera the checkpoint reads that this run does
            not observe is refused, for the reason the groups are, one axis over: every camera's frames are the same
            shape, so a name is the only thing that says which view a model is looking at.

    Returns:
        The policy, on ``device`` and in evaluation mode: an :class:`~policy.act.ACTPolicy` or a
        :class:`~policy.diffusion.DiffusionPolicy`, whichever the file names.

    Raises:
        CheckpointMismatch: If the file is not a checkpoint, names a model this repository does not have, or the run
            does not match what it records.
    """
    payload = load_checkpoint(path)
    record = identity_of(payload)
    # The word the file carries decides what is built, and a name nothing implements is a refusal rather than a guess:
    # the alternative is building one architecture and installing another's tensors into it, which either fails deep
    # inside a load or fits and answers.
    name = str(payload.get("model") or "act")
    if name not in MODEL_BUILDERS:
        raise CheckpointMismatch(
            "model",
            f"the checkpoint says its model is {name!r} and this repository builds {sorted(MODEL_BUILDERS)}; a file "
            f"written by a newer version, or by something else, is not one to guess the architecture of",
        )
    if spec_hash is not None and record.spec_hash and record.spec_hash != spec_hash:
        raise CheckpointMismatch(
            "spec_hash",
            f"the checkpoint was recorded against task spec {record.spec_hash} and this environment is {spec_hash}; "
            f"the observation terms, the success predicate and the MDP are all in that hash, so its weights are for a "
            f"different task",
        )
    if groups is not None and record.groups and tuple(groups) != tuple(record.groups):
        raise CheckpointMismatch(
            "groups",
            f"the checkpoint reads {list(record.groups)} and this run declares {list(groups)}; the group list is the "
            f"order of the model's input channels, so the two have to be the same list",
        )
    config = MODEL_CONFIGS[name].from_dict(payload["config"])
    if cameras is not None:
        observed = tuple(str(name) for name in cameras)
        missing = [view for view in config.sensors.cameras if view not in observed]
        if missing:
            raise CheckpointMismatch(
                "cameras",
                f"the checkpoint reads frames of {list(config.sensors.cameras)} and this run observes {list(observed)}, "
                f"which do not include {missing}; a model's cameras are a selection by name from the views a run "
                f"renders, so a view this run does not observe has no frames to hand it",
            )
    normalizer = Normalizer.from_dict(payload["normalizer"])
    policy = MODEL_BUILDERS[name](
        config=config,
        normalizer=normalizer,
        groups=record.groups or tuple(payload.get("groups", ())) or ("policy",),
        observation_names=payload.get("observation_names", record.observation_names),
        action_names=payload.get("action_names", record.action_names),
        metadata=payload.get("metadata"),
        # What the model's answers *mean*, which is the dataset's business and not the architecture's: the same eight
        # numbers are a resolved joint target in the joint space and a tool pose in the End-Effector one, and the
        # environment's action channel is the action term's own coding of one of them (`policy.actions`).
        space=record.space,
        representation=record.representation,
        # The file carries every weight, the pretrained encoder's body included, so the architectures are built with
        # random ones and `load_state_dict` below installs what was trained. Fetching the pretrained weights here would
        # be a download that is immediately overwritten, and it would make loading a checkpoint depend on the network -
        # which is the one thing an evaluation of an already-trained policy must not need.
        load_pretrained=False,
    )
    policy.load_state_dict(payload["weights"])
    policy.to(device=torch.device(device))
    policy.eval()
    return policy
