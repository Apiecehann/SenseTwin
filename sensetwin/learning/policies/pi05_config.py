"""Configuration for the remotely served OpenPI pi0.5 policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from sensetwin.config.settings import ConfigFileError, build, read_settings
from sensetwin.learning.policies.encoders import (
    EncoderCfg,
    SensorsCfg,
)
from sensetwin.learning.policies.pi05_server_config import (
    OpenPiServerConfig,
)

__all__ = [
    "PI05Config",
    "PI05_MODES",
    "OpenPiServerConfig",
    "read_pi05_config",
]

PI05_MODES = ("abs_joint", "relative_joint", "delta_joint", "delta_eef")
"""Control modes understood by the extracted OpenTacBench declaration."""


def _openpi_sensors() -> SensorsCfg:
    return SensorsCfg(cameras=("scene", "wrist"))


@dataclass(frozen=True, slots=True)
class PI05Config:
    """The remote pi0.5 contract used by SenseTwin evaluation and deployment.

    The server owns the OpenPI/JAX model and checkpoint. This object records
    only the client contract and the declaration extracted from OpenTacBench.
    """

    state_dim: int = 8
    action_dim: int = 8
    chunk_size: int = 20
    state_group: str = "policy"
    control_mode: str = "abs_joint"
    prompt: str = "pick and insert the USB"
    image_size: int = 224
    gripper_max_m: float = 0.039
    sensors: SensorsCfg = field(default_factory=_openpi_sensors)
    server: OpenPiServerConfig = field(
        default_factory=OpenPiServerConfig
    )
    upstream_variant: str = "pi05"
    paligemma_variant: str = "gemma_2b_lora"
    action_expert_variant: str = "gemma_300m_lora"
    discrete_state_input: bool = False

    def __post_init__(self) -> None:
        _validate_scalars(self)
        _validate_mode_shape(self)
        _validate_sensors(self.sensors)
        object.__setattr__(
            self,
            "sensors",
            _sensors_for(tuple(self.sensors.cameras)),
        )

    @property
    def observation_dim(self) -> int:
        """Returns the policy-protocol observation width."""
        return int(self.state_dim)

    @property
    def cameras(self) -> tuple[str, ...]:
        """Returns the base and wrist cameras in request order."""
        return tuple(self.sensors.cameras)

    @property
    def eef_state_mode(self) -> str:
        """Returns the state encoding for an end-effector policy."""
        if self.control_mode != "delta_eef":
            return ""
        if int(self.state_dim) == 10:
            return "rot6d_10"
        return "quat_xyzw_8"

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-able representation."""
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "chunk_size": self.chunk_size,
            "state_group": self.state_group,
            "control_mode": self.control_mode,
            "prompt": self.prompt,
            "image_size": self.image_size,
            "gripper_max_m": self.gripper_max_m,
            "sensors": self.sensors.to_dict(),
            "server": self.server.to_dict(),
            "upstream_variant": self.upstream_variant,
            "paligemma_variant": self.paligemma_variant,
            "action_expert_variant": self.action_expert_variant,
            "discrete_state_input": self.discrete_state_input,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PI05Config":
        """Rebuilds the configuration from stored settings."""
        return cls(
            state_dim=int(
                payload.get("state_dim", payload.get("observation_dim", 8))
            ),
            action_dim=int(payload.get("action_dim", 8)),
            chunk_size=int(payload.get("chunk_size", 20)),
            state_group=str(payload.get("state_group", "policy")),
            control_mode=str(payload.get("control_mode", "abs_joint")),
            prompt=str(payload.get("prompt", "pick and insert the USB")),
            image_size=int(payload.get("image_size", 224)),
            gripper_max_m=float(payload.get("gripper_max_m", 0.039)),
            sensors=SensorsCfg.from_dict(payload.get("sensors", {})),
            server=OpenPiServerConfig.from_dict(
                payload.get("server", {})
            ),
            upstream_variant=str(
                payload.get("upstream_variant", "pi05")
            ),
            paligemma_variant=str(
                payload.get("paligemma_variant", "gemma_2b_lora")
            ),
            action_expert_variant=str(
                payload.get(
                    "action_expert_variant", "gemma_300m_lora"
                )
            ),
            discrete_state_input=bool(
                payload.get("discrete_state_input", False)
            ),
        )


def _validate_mode_shape(config: PI05Config) -> None:
    mode = str(config.control_mode)
    if mode == "delta_eef":
        _validate_eef_shape(config)
    else:
        _validate_joint_shape(config)


def _validate_scalars(config: PI05Config) -> None:
    if str(config.control_mode) not in PI05_MODES:
        raise ValueError(f"unknown Pi0.5 control_mode {config.control_mode!r}")
    _validate_positive_fields(config)
    _validate_text_fields(config)
    if float(config.gripper_max_m) < 0.0:
        raise ValueError("Pi0.5 gripper_max_m cannot be negative")


def _validate_positive_fields(config: PI05Config) -> None:
    for name, value in (
        ("state_dim", config.state_dim),
        ("action_dim", config.action_dim),
        ("chunk_size", config.chunk_size),
        ("image_size", config.image_size),
    ):
        _positive_int(value, name)


def _validate_text_fields(config: PI05Config) -> None:
    _positive_text(config.state_group, "state_group")
    _positive_text(config.prompt, "prompt")


def _positive_int(value: int, name: str) -> None:
    if int(value) < 1:
        raise ValueError(f"Pi0.5 {name} must be positive")


def _positive_text(value: str, name: str) -> None:
    if not str(value).strip():
        raise ValueError(f"Pi0.5 {name} cannot be empty")


def _validate_joint_shape(config: PI05Config) -> None:
    if int(config.state_dim) != 8 or int(config.action_dim) != 8:
        raise ValueError(
            f"{config.control_mode} requires state_dim=8 and action_dim=8"
        )


def _validate_eef_shape(config: PI05Config) -> None:
    if int(config.state_dim) not in (8, 10) or int(config.action_dim) != 7:
        raise ValueError(
            "delta_eef requires state_dim 8 or 10 and action_dim=7"
        )


def _validate_sensors(sensors: SensorsCfg) -> None:
    cameras = tuple(sensors.cameras)
    if len(cameras) != 2:
        raise ValueError("Pi0.5 vision requires exactly two cameras")
    _validate_camera_names(cameras)


def _validate_camera_names(cameras: tuple[str, ...]) -> None:
    if len(set(cameras)) != len(cameras):
        raise ValueError("Pi0.5 camera names must be distinct")
    if any(not str(name).strip() for name in cameras):
        raise ValueError("Pi0.5 camera names cannot be empty")


def _sensors_for(cameras: tuple[str, ...]) -> SensorsCfg:
    return SensorsCfg(
        cameras=cameras,
        encoders=tuple(
            EncoderCfg(source=camera, name="openpi")
            for camera in cameras
        ),
    )


def read_pi05_config(
    path: str | Path,
    *,
    prompt: str | None = None,
    host: str | None = None,
    port: int | None = None,
) -> PI05Config:
    """Reads a Pi0.5 policy file and applies command-line overrides."""
    source, raw = read_settings(path)
    data = _named_remote_config(raw, source)
    _apply_overrides(data, prompt=prompt, host=host, port=port)
    return build(PI05Config, data, source)


def _named_remote_config(
    raw: Mapping[str, Any], source: Path
) -> dict[str, Any]:
    data = dict(raw)
    model = data.pop("model", None)
    if model != "pi05":
        raise ConfigFileError(
            source, "model", f"is {model!r}, and this file must name 'pi05'"
        )
    return data


def _apply_overrides(
    data: dict[str, Any],
    *,
    prompt: str | None,
    host: str | None,
    port: int | None,
) -> None:
    if prompt is not None:
        data["prompt"] = str(prompt)
    if host is not None or port is not None:
        server = dict(data.get("server", {}))
        _set_endpoint(server, host=host, port=port)
        data["server"] = server


def _set_endpoint(
    server: dict[str, Any],
    *,
    host: str | None,
    port: int | None,
) -> None:
    if host is not None:
        server["host"] = str(host)
    if port is not None:
        server["port"] = int(port)
