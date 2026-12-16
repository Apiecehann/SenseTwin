"""The sensor side of a configuration: which sensed inputs a model reads, and what reads each one.

`EncoderCfg` is one input's reader as a statement — its group and name, the block, the model, and the flags — and
`SensorsCfg` is the four facts every model that reads a sensed array states the same way. They are separate from the
blocks themselves because a configuration is stored, compared and round-tripped through JSON, which a live `nn.Module`
cannot do, and `sensed_arrays` is the one place the arrays they describe are checked on the way in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from sensetwin.learning.policies.encoders_blocks import BACKBONES, ENCODERS


CAMERA_GROUP: str = "camera"
"""The observation group a camera's frames arrive in [-]; ``tasks.spec.CAMERA_GROUP``, which is the same string.

Named here rather than imported, because the encoder tier reads *any* sensed group and does not import the task layer:
this is the group a sensor entry names when it states nothing, and ``tests/integration/test_sensor_vocabulary.py`` asserts
the two constants agree so the one fact has one home and a check rather than a copy that drifts.
"""


@dataclass(frozen=True, slots=True)
class EncoderCfg:
    """One camera's encoder, as a statement rather than an object.

    A configuration and not a module, for the same reason :class:`~policy.act.ACTConfig` is: it is stored in a
    checkpoint, compared, and round-tripped through JSON, none of which a live ``nn.Module`` can do. The block is built
    from this by :func:`build_encoder` when a model is built.

    Attributes:
        source: The input's own name inside its group — a camera *view* in the model's ``cameras``, a pad in a tactile
            group — never a position, so a stored configuration says *which* input it is for even if the list is
            reordered.
        group: The observation group the input arrives in: :data:`CAMERA_GROUP` for a camera's frames, or the name of
            any other sensed group a task publishes. This is what makes a second kind of sensor a configuration entry
            rather than a second input path: the block reads whichever group names it.
        name: Which block: a registered name (:func:`encoder_names`) or ``module.path:Attribute`` for a user's own.
        model: The model inside that block — a ``timm`` catalogue name, a torchvision ResNet name, or whatever a user's
            block reads. Free-form: the block that needs it refuses an empty one, naming itself.
        pretrained: Whether the block starts from pretrained weights rather than random ones. A *download* the first
            time (the hub caches it), and the one flag that separates "a pretrained encoder" from "a random one".
        frozen: Whether the pretrained body is kept fixed and only the projection into the transformer is trained.
        in_chans: Channels of sensor data the block reads [-]. The camera group carries three.
        resize: Whether frames are resized to the model's own declared input size when the two differ. On by default,
            because a fixed-size model given another size fails in its position embedding; ``False`` is for a block that
            has been made size-agnostic (``timm``'s ``dynamic_img_size``, for one).
        options: Extra keyword arguments handed to the block's own constructor, as key/value pairs. For ``timm`` these
            are ``timm.create_model``'s, so ``options={"dynamic_img_size": True}`` is reachable without a code change.
    """

    source: str
    group: str = CAMERA_GROUP
    name: str = "resnet"
    model: str = ""
    pretrained: bool = False
    frozen: bool = False
    in_chans: int = 3
    resize: bool = True
    options: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not str(self.source).strip():
            raise ValueError("an encoder reads one input of one group, so it names that input (source)")
        if not str(self.group).strip():
            raise ValueError(
                f"the encoder for {self.source!r} names no observation group; an input arrives in a group "
                f"(policy.encoders.CAMERA_GROUP for a camera's frames), and a block with no group has no row to read"
            )
        if not str(self.name).strip():
            raise ValueError(
                f"an encoder for {self.source!r} names its block: a registered name ({sorted(ENCODERS)}) or "
                f"'module.path:Attribute'"
            )
        if int(self.in_chans) < 1:
            raise ValueError(f"an encoder reads at least one channel; got {self.in_chans}")
        # `options` arrives either as a mapping (a Python caller, which is the readable form) or as the pairs a config
        # file and a checkpoint round-trip as. Normalising once, here, is what makes the two the same object: a
        # frozen dataclass cannot be edited afterwards, and an unnormalised mapping would compare unequal to its own
        # stored form.
        normalised = tuple(sorted((str(key), value) for key, value in dict(self.options).items()))
        for key, _ in normalised:
            if not key:
                raise ValueError(f"an encoder option needs a name; got {dict(self.options)!r}")
        object.__setattr__(self, "options", normalised)

    def option_map(self) -> dict[str, Any]:
        """Returns :attr:`options` as a dictionary.

        Returns:
            One entry per option, in the order they are stored.
        """
        return {key: value for key, value in self.options}

    def describe(self) -> str:
        """Returns one line naming what this encoder is, for a run record or a log.

        Returns:
            ``name:model`` plus the flags that are not the default, e.g. ``timm:vit_tiny_patch16_224[pretrained]``.
        """
        head = f"{self.name}:{self.model}" if self.model else self.name
        flags = []
        if self.pretrained:
            flags.append("pretrained")
        if self.frozen:
            flags.append("frozen")
        if int(self.in_chans) != 3:
            flags.append(f"{int(self.in_chans)}ch")
        if not self.resize:
            flags.append("no-resize")
        return f"{head}[{', '.join(flags)}]" if flags else head

    def qualified(self) -> str:
        """Returns :attr:`source` prefixed by its group when that group is not the camera group.

        A camera view is named by itself everywhere in this repository's records (``wrist``), so the ordinary case stays
        one word; an input in another group says which group it came from, because ``pad`` and ``wrist`` in one summary
        line would otherwise not say which sensor a reader was looking at.

        Returns:
            ``source``, or ``group:source``.
        """
        return self.source if self.group == CAMERA_GROUP else f"{self.group}:{self.source}"

    def to_dict(self) -> dict[str, Any]:
        """Returns the configuration as a JSON-able dictionary.

        Returns:
            One entry per field, with ``options`` as an object.
        """
        return {
            "source": self.source,
            "group": self.group,
            "name": self.name,
            "model": self.model,
            "pretrained": bool(self.pretrained),
            "frozen": bool(self.frozen),
            "in_chans": int(self.in_chans),
            "resize": bool(self.resize),
            "options": self.option_map(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EncoderCfg":
        """Rebuilds a configuration from :meth:`to_dict` output.

        Args:
            payload: The stored configuration.

        Returns:
            The configuration.
        """
        return cls(
            source=str(payload.get("source", "")),
            group=str(payload.get("group", CAMERA_GROUP)),
            name=str(payload.get("name", "resnet")),
            model=str(payload.get("model", "")),
            pretrained=bool(payload.get("pretrained", False)),
            frozen=bool(payload.get("frozen", False)),
            in_chans=int(payload.get("in_chans", 3)),
            resize=bool(payload.get("resize", True)),
            options=dict(payload.get("options", {})),
        )


@dataclass(frozen=True, slots=True)
class SensorsCfg:
    """The sensor side of a model's configuration: the sensed inputs it reads, and what reads each one.

    One object rather than four fields repeated in every model's configuration, because **every** model that reads a
    sensed array states those four things the same way: the camera views, the model and weights behind a view that names
    no encoder of its own, and the per-input overrides. What checks them is this tier's own validation — the camera
    observation group carries three channels per pixel, and :data:`BACKBONES` is the set of torchvision ResNets — so a
    second model reading frames holds one of these instead of a copy of the checks.

    **A sensor is the role and a camera is one kind.** What a model reads through this is any observation group that
    publishes an array rather than a row of state: cameras today, a tactile pad or a depth field tomorrow. Every entry
    names its :attr:`~EncoderCfg.group`, so a second group is an entry here and not a second input path — and each
    group's own channel count is what its blocks read, so the three-channel rule below is the *camera* group's and not
    the tier's.

    Attributes:
        cameras: Camera view names the camera group's axis is in order. Empty means a model that reads no camera; a
            model that reads no sensed input at all is that, with no :attr:`encoders` either.
        backbone: ``torchvision`` ResNet name the **default** encoder uses; only read when :attr:`cameras` is not empty
            and the camera has no entry of its own in :attr:`encoders`.
        pretrained: Whether the default encoder starts from ImageNet weights. The same rule as :attr:`backbone`.
        encoders: Per-input encoders (:class:`EncoderCfg`), each naming the group it arrives in and the input it reads.
            A camera with no entry is read through the default built from :attr:`backbone`/:attr:`pretrained`, so an
            empty tuple is the configuration in which every camera is read the same way; an entry in another group is
            that group's own reader.
    """

    cameras: tuple[str, ...] = ()
    backbone: str = "resnet18"
    pretrained: bool = False
    encoders: tuple[EncoderCfg, ...] = ()

    def __post_init__(self) -> None:
        seen: list[tuple[str, str]] = []
        for config in self.encoders:
            pair = (config.group, config.source)
            if pair in seen:
                raise ValueError(
                    f"{config.source!r} in the group {config.group!r} has two encoders configured; one input is read "
                    f"by one block, and which of the two would win is not something a run should have to know"
                )
            seen.append(pair)
        unknown = [
            config.source
            for config in self.encoders
            if config.group == CAMERA_GROUP and config.source not in self.cameras
        ]
        if unknown:
            raise ValueError(
                f"the encoders name {unknown}, which this model's cameras {list(self.cameras)} do not hold; an encoder "
                f"for a camera the model never reads is a setting that would never land"
            )
        for group, inputs in self._by_group().items():
            channels = {int(config.in_chans) for config in inputs}
            if len(channels) != 1:
                raise ValueError(
                    f"the encoders reading the group {group!r} read {sorted(channels)} channels; a group's inputs "
                    f"arrive as one tensor, so they are read with one channel count"
                )
            if group == CAMERA_GROUP and channels != {3}:
                # Not this tier's rule but the camera group's: `tasks.mdp.cameras` writes three channels per pixel, and
                # a block configured for another count would be handed frames of the wrong one. Saying so here is what
                # keeps a depth-shaped configuration from being trained on colour. Another group states its own count,
                # and nothing here assumes what it is.
                raise ValueError(
                    f"an encoder here reads {sorted(channels)[0]} channel(s) and the camera observation group carries "
                    f"three per pixel (tasks.mdp.cameras); a sensor with another channel count has to be carried by "
                    f"that observation term before an encoder can read it (name it as its own group instead)"
                )
        for config in self.effective_encoders():
            if config.name == "resnet" and config.model not in BACKBONES:
                raise ValueError(
                    f"unknown backbone {config.model!r} for {config.source!r}; the resnet encoder knows "
                    f"{list(BACKBONES)}, and another model is named by another encoder (encoders=..., "
                    f"policy.encoders.encoder_names())"
                )
        if self.pretrained and not self.cameras and not self.encoders:
            raise ValueError(
                "pretrained weights are the image backbone's; a model with no camera has no backbone to load"
            )

    def _by_group(self) -> dict[str, tuple[EncoderCfg, ...]]:
        """Returns the effective inputs of every sensed group, in :meth:`sensor_groups`' order."""
        return {group: self.inputs(group) for group in self.sensor_groups()}

    @property
    def has_sensors(self) -> bool:
        """Whether this model reads any sensed array at all [-]: the camera group, or any other group an entry names."""
        return bool(self.sensor_groups())

    @property
    def camera_group(self) -> str:
        """The observation group the camera views in :attr:`cameras` arrive in [-]; :data:`CAMERA_GROUP`. """
        return CAMERA_GROUP

    def sensor_groups(self) -> tuple[str, ...]:
        """Returns the observation groups this model reads as sensed arrays, in the order its inputs are indexed [-].

        The camera group first — it is the one this tier holds a default block for — then every other group an entry
        names, in the order the entries state. A model with no cameras and no entries reads no sensed array.
        """
        groups: list[str] = [CAMERA_GROUP] if self.cameras else []
        for config in self.encoders:
            if config.group not in groups:
                groups.append(config.group)
        return tuple(groups)

    def channels(self, group: str) -> int:
        """Returns the channels per element the group's inputs are read with [-]; zero for a group this model ignores.

        Per group rather than one number per model, because a tactile pad and a colour frame are different kinds of
        array. A model whose encoders disagreed *within* one group would have to be handed a differently shaped tensor
        per input, which is a different architecture and not a setting, and that is what :meth:`__post_init__` refuses.
        """
        inputs = self.inputs(group)
        return int(inputs[0].in_chans) if inputs else 0

    def effective_encoders(self) -> tuple[EncoderCfg, ...]:
        """Returns the encoder each sensed input is read through, in :meth:`sensor_groups`' order.

        The one place the shorthand and the explicit form meet: a camera named in :attr:`encoders` is read through that
        entry, and a camera that names none through the default built from :attr:`backbone` and :attr:`pretrained`; an
        entry in another group is read through itself. So the effective list is always one per sensed input, and a run
        never has to ask which of the two fields won.
        """
        stated = {(config.group, config.source): config for config in self.encoders}
        effective = [
            stated.get(
                (CAMERA_GROUP, camera),
                EncoderCfg(
                    source=camera,
                    group=CAMERA_GROUP,
                    name="resnet",
                    model=self.backbone,
                    pretrained=bool(self.pretrained),
                ),
            )
            for camera in self.cameras
        ]
        effective.extend(config for config in self.encoders if config.group != CAMERA_GROUP)
        return tuple(effective)

    def inputs(self, group: str) -> tuple[EncoderCfg, ...]:
        """Returns the encoders reading one sensed group, in :meth:`effective_encoders`' order [-].

        Empty for a group this model does not read, which is what a caller that has an observation row in hand asks
        before handing it over.
        """
        return tuple(entry for entry in self.effective_encoders() if entry.group == group)

    def encoder_summary(self) -> tuple[str, ...]:
        """Returns what each sensed input is read through, as ``input=block`` lines [-].

        The readable form of :meth:`effective_encoders`, for a log line and a run record: "which encoder was this
        trained through" is then answerable from the configuration alone, without the module objects. A camera view is
        named by itself and an input in another group as ``group:input`` (:meth:`EncoderCfg.qualified`).
        """
        return tuple(f"{entry.qualified()}={entry.describe()}" for entry in self.effective_encoders())

    def to_dict(self) -> dict[str, Any]:
        """Returns the sensor side as a JSON-able dictionary.

        Returns:
            One entry per field, with ``cameras`` as a list and ``encoders`` as a list of dictionaries — the first a
            shorthand for the camera group's inputs, the second every input this model states, group and all.
        """
        return {
            "cameras": list(self.cameras),
            "backbone": self.backbone,
            "pretrained": bool(self.pretrained),
            "encoders": [config.to_dict() for config in self.encoders],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SensorsCfg":
        """Rebuilds a sensor side from :meth:`to_dict` output.

        Args:
            payload: The stored configuration.

        Returns:
            The sensor side.
        """
        return cls(
            cameras=tuple(str(name) for name in payload.get("cameras", ())),
            backbone=str(payload.get("backbone", "resnet18")),
            pretrained=bool(payload.get("pretrained", False)),
            encoders=tuple(EncoderCfg.from_dict(entry) for entry in payload.get("encoders", ())),
        )


def sensed_arrays(
    sensed: Mapping[str, torch.Tensor] | None,
    sensors: SensorsCfg,
    *,
    batch: int,
    named: str,
) -> dict[str, torch.Tensor]:
    """Returns a sensed input split by observation group, refusing one the configuration cannot use.

    The one place a model's sensed input is checked, for the same reason there is one place its observation vector is
    assembled (:func:`policy.interfaces.observation_vector`): what can be wrong with it is the same for every model, and
    none of it is a shape the network would report usefully. A group the configuration does not read is refused by name
    rather than ignored — a sensor a model was not built for is a different model — a group it does read that did not
    arrive is refused with the shape it should have had, and a group whose array is not
    ``(batch, inputs, height, width, channels)`` is refused before a convolution reads a grid of the wrong rank.

    Args:
        sensed: Observation group name to that group's array, as the controller or the loop hands it over, or ``None``.
        sensors: The model's sensor side, which says which groups it reads and how many inputs and channels each has.
        batch: How many observations the call holds.
        named: What to call the model in a refusal, e.g. ``"this ACT"``.

    Returns:
        One array per group in :meth:`SensorsCfg.sensor_groups`' order; one entry per group, because the arrays of one
        group arrive as one tensor and a group is the granularity a model reads at.

    Raises:
        ValueError: If a group arrived that the model does not read, if one it reads did not, or if an array's axes do
            not match the batch, the group's input count and its channel count — each naming both sides.
    """
    read = sensors.sensor_groups()
    extra = [name for name in (tuple(sensed) if sensed else ()) if name not in read]
    if extra:
        raise ValueError(
            f"{named} reads the sensed groups {list(read)} and was handed {extra}; a group it does not read would be "
            f"silently ignored, and a sensor a model was not built for is a different model"
        )
    arrays: dict[str, torch.Tensor] = {}
    for group in read:
        inputs = len(sensors.inputs(group))
        channels = int(sensors.channels(group))
        array = None if sensed is None else sensed.get(group)
        if array is None:
            raise ValueError(
                f"{named} reads the group {group!r}, whose {inputs} input(s) arrive as one array of shape "
                f"({batch}, {inputs}, height, width, {channels}) - the renderer's layout, which each encoder prepares; "
                f"none was handed over"
            )
        bad_rank = (array.ndim != 5) if group == CAMERA_GROUP else (array.ndim < 3)
        if (
            bad_rank
            or int(array.shape[0]) != int(batch)
            or int(array.shape[1]) != inputs
            or int(array.shape[-1]) != channels
        ):
            raise ValueError(
                f"the group {group!r} arrives as ({batch}, {inputs}, height, width, {channels}) - the renderer's own "
                f"layout, which each encoder prepares; got {tuple(array.shape)}"
            )
        arrays[group] = array
    return arrays
