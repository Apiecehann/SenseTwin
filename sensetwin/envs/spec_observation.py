"""The observation surface of a task: the group vocabulary, the camera group and the readers that resolve them.

The surface is the independent variable of an observation-scaling study, so it is stated explicitly: named groups with
their kinds, dimensions and required capabilities, the one name a picture enters the MDP as (:data:`CAMERA_GROUP`) and
the two helpers that read a surface back (:func:`observation_channel_names`, :func:`camera_groups`). Pure stdlib, like
the rest of the spec; :mod:`tasks.spec` is the face of this split and re-exports every name here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


CAMERA_GROUP: str = "camera"
"""Name of the observation group a camera's frames enter the MDP as [-].

Defined here rather than in the config because it is a **spec** name: it is what a policy's ``obs_groups`` mapping
names, what a checkpoint's identity records, and what a dataset has to select with, so the one place it can live is
beside the group vocabulary itself. The config's field is called the same thing, because the observation manager keys a
group by its field's name.
"""


class ObservationKind(StrEnum):
    """Kind of data an observation group carries."""

    STATE = "state"
    """Low-dimensional proprioceptive / object state (the default)."""

    RGB = "rgb"
    DEPTH = "depth"
    SEGMENTATION = "segmentation"
    POINTCLOUD = "pointcloud"
    TACTILE = "tactile"


@dataclass(frozen=True, slots=True)
class ObservationGroup:
    """One named observation group.

    Group names are the interface between a task and a policy: ``RslRlVecEnvWrapper`` returns a ``TensorDict`` keyed
    by group, and rsl_rl's agent config maps algorithmic sets onto groups through
    ``obs_groups = {"policy": ["policy"], "critic": ["policy", "privileged"]}``.

    Attributes:
        name: Group name, e.g. ``"policy"``.
        kind: Kind of data carried.
        dim: Flattened per-environment dimension of the group.
        dtype: Element dtype name, as a string for serialization.
        terms: MDP term names composing the group, in order.
        history_length: Frames of history, ``0`` for none.
        requires: Capability strings this group needs, e.g. ``("camera.depth",)``.
        decimation: Update decimation relative to the environment step.
        image_shape: ``(height, width)`` of one image for a group whose kind is an image [px], or ``()`` for a group
            of numbers. Declared because a *flattened* width says how many numbers there are and not how they are laid
            out: a model's image input is ``(cameras, 3, height, width)``, so the two numbers are what turns this
            group's row back into pictures, and a run that had to infer them from the width alone would be guessing.
    """

    name: str
    dim: int
    kind: ObservationKind = ObservationKind.STATE
    dtype: str = "float32"
    terms: tuple[str, ...] = ()
    history_length: int = 0
    requires: tuple[str, ...] = ()
    decimation: int = 1
    image_shape: tuple[int, int] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def flattened_dim(self) -> int:
        """Total per-environment dimension including history [elements]."""
        return self.dim * max(1, self.history_length) if self.history_length else self.dim

    @property
    def is_image(self) -> bool:
        """Whether this group is pictures rather than numbers [-]: an image kind with a pixel grid declared."""
        return self.kind is not ObservationKind.STATE

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {
            "name": self.name,
            "kind": str(self.kind),
            "dim": self.dim,
            "dtype": self.dtype,
            "terms": list(self.terms),
            "history_length": self.history_length,
            "requires": list(self.requires),
            "decimation": self.decimation,
            "image_shape": list(self.image_shape),
            **({"metadata": self.metadata} if self.metadata else {}),
        }


@dataclass(frozen=True, slots=True)
class ObservationSpec:
    """The observation surface of a task.

    Attributes:
        groups: Observation groups, in policy-visible order.
        concatenate_dim: Concatenation axis for each group. The warp observation manager's fast path only supports
            ``0`` or ``-1``; anything else is rejected before boot.
    """

    groups: tuple[ObservationGroup, ...] = ()
    concatenate_dim: int = -1

    def group(self, name: str) -> ObservationGroup:
        """Returns the group called *name*.

        Raises:
            KeyError: If no such group is declared.
        """
        for group in self.groups:
            if group.name == name:
                return group
        raise KeyError(f"unknown observation group {name!r}; declared: {[g.name for g in self.groups]}")

    def total_dim(self, name: str) -> int:
        """Returns the flattened dimension of group *name* [elements]."""
        return self.group(name).flattened_dim

    def capabilities(self) -> tuple[str, ...]:
        """Returns the sorted, de-duplicated capability strings required by all groups."""
        return tuple(sorted({cap for group in self.groups for cap in group.requires}))

    def camera(self) -> ObservationGroup | None:
        """Returns the group the camera's frames enter as, or ``None`` when the task observes no view.

        One group name for the whole framework (:data:`CAMERA_GROUP`), because it is the name a policy's ``obs_groups``
        mapping and a checkpoint's identity use, and because a second camera group would be a second answer to "which
        group is the picture" for every reader that has to find one.
        """
        for group in self.groups:
            if group.name == CAMERA_GROUP:
                return group
        return None

    def state_groups(self) -> tuple[ObservationGroup, ...]:
        """Returns the groups that are numbers, in declared order [-]: these are the ones a vector model reads."""
        return tuple(group for group in self.groups if not group.is_image)

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-serializable view."""
        return {"concatenate_dim": self.concatenate_dim, "groups": [g.to_dict() for g in self.groups]}


def observation_channel_names(group: str, term: str, width: int) -> tuple[str, ...]:
    """Returns the column names of one observation term of one group, in channel order.

    The one place the naming rule lives, because two things depend on it and they have to agree: a **recording** names
    its observation columns with it (`runtime.record.blocks_for_groups`, which is what a dataset's
    ``observation.state`` columns are called) and a **run** reads a model's own channels back out of a group's row by
    name (`policy.adapter.ModelController`). A name that one wrote and the other did not look up is a channel the model
    quietly does not get.

    A one-channel term is named by the term alone — ``policy.side_command`` — and only a wider one carries an index:
    ``policy.joint_pos_rel.3``. That is not a special case but the vocabulary's own shape: a scalar observation *is*
    the term, and ``policy.side_command.0`` would name a channel the recording never wrote.

    Args:
        group: Group name, e.g. ``"policy"``.
        term: MDP term name within the group, e.g. ``"joint_pos_rel"``.
        width: Channels the term contributes [-]; must be positive.

    Returns:
        One name per channel, in order.

    Raises:
        ValueError: If the width is not positive, which is a term that contributes no column.
    """
    if width < 1:
        raise ValueError(f"observation term {group}.{term} is {width} channel(s) wide")
    name = f"{group}.{term}"
    return (name,) if width == 1 else tuple(f"{name}.{index}" for index in range(width))


def camera_groups(cfg: Any) -> tuple[ObservationGroup, ...]:
    """Returns the camera observation group a config declares, or nothing when it observes no view.

    Read off the *config* rather than resolved here, and that is what keeps this module pure: the group's width and its
    views are what :meth:`tasks.cfg.SensorsCfg.observation` resolved from the mounts when the config was built, and this
    is the same statement in the spec's own vocabulary. Nothing is recomputed, so the spec cannot describe a frame shape
    the environment did not build — and the environment checks the declared width against the manager's at construction
    (``tasks.env.TaskEnv._validate_spec_against_runtime``).

    The group is declared as **not state**: ``kind="rgb"``, a width in pixels and a capability (``("camera.rgb",)``)
    that says what has to be present to fill it. A task whose observation surface is an image is a different task from
    one whose surface is numbers, and a spec that called both "state" would let a boot that cannot see colour hand a
    model a row of zeros.

    Args:
        cfg: The task config, whose ``observations.camera`` group carries the resolved views and shape.

    Returns:
        ``(camera_group,)`` or ``()``.
    """
    from sensetwin.envs.sensed import CAMERA_MODALITIES
    groups = []
    for modality, (name, channels, dtype, units, frame) in CAMERA_MODALITIES.items():
        declared = getattr(getattr(cfg, "observations", None), name, None)
        if declared is None:
            continue
        frames = declared.frames.params
        metadata = {} if modality == "rgb" else {
            "channels": channels, "units": units, "coordinate_frame": frame,
            "source_sensors": list(frames["views"]), "privileged": False,
            "validity_channel": channels - 1,
        }
        groups.append(ObservationGroup(
            name=name, kind=ObservationKind.RGB if modality == "rgb" else ObservationKind(modality),
            dim=int(frames["out_dim"]), dtype="float32", terms=tuple(frames["views"]),
            requires=("camera.rgb",) if modality == "rgb" else ("camera.depth",),
            image_shape=(int(frames["height"]), int(frames["width"])), metadata=metadata))
    return tuple(groups)


def force_groups(cfg: Any) -> tuple[ObservationGroup, ...]:
    if not getattr(cfg.sensors, "force_observe", False):
        return ()
    from sensetwin.robots.profiles import robot_profile
    profile = robot_profile(cfg.robot)
    return (ObservationGroup(
        name="force", dim=7, terms=("contact", "valid"),
        metadata={"units": "N", "coordinate_frame": "world",
                  "measurement": "per_body_net_contact_resultant",
                  "source_sensors": ["contact"], "body_order": list(profile.finger_bodies),
                  "components": ["x", "y", "z"], "privileged": False,
                  "sampling": "pre_action_control_read", "torque": "unsupported",
                  "validity_term": "force.valid", "sample_hz": 1 / (cfg.sim.dt * cfg.decimation)}),)
