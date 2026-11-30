"""ACT's configuration: the architecture's shape, as the statement a model file is typed against.

`ACTConfig` is frozen and stored in a checkpoint rather than built beside the network it describes, and the sensor
side it derives is the encoder tier's own object (`policy.encoders.SensorsCfg`), so the rules about which cameras
exist and what reads each one are written once; `deps/settings.py` types a YAML file against these fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from sensetwin.learning.policies.encoders import EncoderCfg, SensorsCfg


@dataclass(frozen=True, slots=True)
class ACTConfig:
    """The architecture's shape, and nothing about how it is trained.

    The defaults are ACT's published ones (``hidden_dim`` 512, ``dim_feedforward`` 3200, eight heads, four encoder and
    seven decoder layers, dropout 0.1, a 32-wide latent, a KL weight of 10). They are not tuned here, and the two that
    this study changes are the two it has to: the observation and action widths, which are the task's, and
    ``cameras=()`` — a camera a task observes or a dataset holds frames of is read by naming it in ``cameras``, and the
    state-only configuration is the default rather than the only one.

    Attributes:
        observation_dim: Input observation channels [-].
        action_dim: Action channels the model answers [-].
        chunk_size: Actions per answer [-]; one learned query token each.
        hidden_dim: Transformer width [-].
        nheads: Attention heads [-]; ``hidden_dim`` must divide by it.
        dim_feedforward: Feed-forward width [-].
        encoder_layers: Layers in each of the two encoders [-].
        decoder_layers: Layers in the decoder [-]; every one of them predicts the chunk.
        latent_dim: Width of the CVAE's latent [-].
        dropout: Dropout probability [-].
        pre_norm: Whether the transformer layers normalise before their sublayers rather than after.
        kl_weight: Weight of the KL term in the loss [-].
        cameras: Camera names the frame tensor's second axis is in order. Empty means a state-only ACT.
        backbone: ``torchvision`` ResNet name the **default** encoder uses; only read when ``cameras`` is not empty and
            the camera has no entry of its own in ``encoders``.
        pretrained: Whether the default encoder starts from ImageNet weights. The same rule as ``backbone``.
        encoders: Per-camera encoders (`policy.encoders.EncoderCfg`), each naming the camera it is for. A camera with no
            entry is read through the default encoder built from ``backbone``/``pretrained``, so an empty tuple is
            exactly the configuration every existing checkpoint was trained with, and one entry is one camera read
            differently (`docs/09-policy` §7b).
    """

    observation_dim: int
    action_dim: int
    chunk_size: int = 100
    hidden_dim: int = 512
    nheads: int = 8
    dim_feedforward: int = 3200
    encoder_layers: int = 4
    decoder_layers: int = 7
    latent_dim: int = 32
    dropout: float = 0.1
    pre_norm: bool = False
    kl_weight: float = 10.0
    cameras: tuple[str, ...] = ()
    backbone: str = "resnet18"
    pretrained: bool = False
    encoders: tuple[EncoderCfg, ...] = ()

    def __post_init__(self) -> None:
        for name in ("observation_dim", "action_dim", "chunk_size", "hidden_dim", "nheads", "latent_dim"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} is positive; got {getattr(self, name)}")
        if self.dim_feedforward < 1:
            raise ValueError(f"dim_feedforward is positive; got {self.dim_feedforward}")
        if self.hidden_dim % self.nheads != 0:
            raise ValueError(
                f"hidden_dim {self.hidden_dim} does not divide into {self.nheads} heads; each head needs a whole width"
            )
        if self.hidden_dim % 4 != 0:
            # The 2-D sine position embedding pairs channels as (sin, cos) over the feature map, and the CVAE's own
            # table interleaves the same way: half the width is sine and half is cosine, so the width has to be a
            # multiple of four for the two axes to hold equal halves.
            raise ValueError(f"hidden_dim must be divisible by 4 for the sine position tables; got {self.hidden_dim}")
        if self.encoder_layers < 1 or self.decoder_layers < 1:
            raise ValueError(
                f"a transformer has at least one encoder and one decoder layer; got {self.encoder_layers} and "
                f"{self.decoder_layers}"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout is in [0, 1); got {self.dropout}")
        if self.kl_weight < 0.0:
            raise ValueError(f"kl_weight is non-negative; got {self.kl_weight}")
        # The sensor side is one object (`policy.encoders.SensorsCfg`) and it does its own checking: which camera views
        # exist, what reads each one, and whether the channel count is one the camera observation group can carry.
        # Building it here is what makes those rules the encoder tier's rather than this configuration's - a second
        # model that reads frames holds the same object and inherits them instead of copying them.
        self.sensors

    @property
    def has_sensors(self) -> bool:
        """Whether this configuration reads any sensed array at all [-]. """
        return self.sensors.has_sensors

    @property
    def sensors(self) -> SensorsCfg:
        """The sensor side of this configuration, as the encoder tier's own object.

        The flat fields (:attr:`cameras`, :attr:`backbone`, :attr:`pretrained`, :attr:`encoders`) are what every
        existing checkpoint stores and what a model file's ``sensors:`` block fills in, so they stay; this is the same
        four facts in the
        form a model that reads sensed arrays holds, and reading it is where they are validated. A property rather than
        a method, because a configuration *states* its sensor side and does not compute one per call
        (:class:`policy.interfaces.PolicyConfig`).
        """
        return SensorsCfg(
            cameras=tuple(self.cameras),
            backbone=str(self.backbone),
            pretrained=bool(self.pretrained),
            encoders=tuple(self.encoders),
        )

    def effective_encoders(self) -> tuple[EncoderCfg, ...]:
        """Returns the encoder each sensed input is read through, in the camera group's order.

        Returns:
            One :class:`~policy.encoders.EncoderCfg` per sensed input; empty for a state-only ACT.
        """
        return self.sensors.effective_encoders()

    def encoder_summary(self) -> tuple[str, ...]:
        """Returns what each sensed input is read through, as ``input=block`` lines [-]. """
        return self.sensors.encoder_summary()

    def to_dict(self) -> dict[str, Any]:
        """Returns the configuration as a JSON-able dictionary.

        Returns:
            One entry per field, with ``cameras`` as a list and ``encoders`` as a list of dictionaries.
        """
        return {
            "observation_dim": int(self.observation_dim),
            "action_dim": int(self.action_dim),
            "chunk_size": int(self.chunk_size),
            "hidden_dim": int(self.hidden_dim),
            "nheads": int(self.nheads),
            "dim_feedforward": int(self.dim_feedforward),
            "encoder_layers": int(self.encoder_layers),
            "decoder_layers": int(self.decoder_layers),
            "latent_dim": int(self.latent_dim),
            "dropout": float(self.dropout),
            "pre_norm": bool(self.pre_norm),
            "kl_weight": float(self.kl_weight),
            "cameras": list(self.cameras),
            "backbone": self.backbone,
            "pretrained": bool(self.pretrained),
            "encoders": [config.to_dict() for config in self.encoders],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ACTConfig":
        """Rebuilds a configuration from :meth:`to_dict` output.

        Args:
            payload: The stored configuration.

        Returns:
            The configuration.
        """
        fields = dict(payload)
        fields["cameras"] = tuple(fields.get("cameras", ()))
        fields["encoders"] = tuple(EncoderCfg.from_dict(entry) for entry in fields.get("encoders", ()))
        return cls(**fields)
