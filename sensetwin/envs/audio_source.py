"""Environment adapter for the explicit pre-step device-audio coordinator."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from sensetwin.sensors.audio.audio_sensor import audio_entity_name
from sensetwin.sensors.audio.device import device_tensor
from sensetwin.sensors.audio.pose_device import resolve_audio_poses_device
from sensetwin.sim.audio import (
    AudioSourceCfg,
    AudioSourceSimulator,
    AudioStepInputs,
    AudioStepRuntime,
)
from sensetwin.sim.audio.excitation import resolve_excitation_config

__all__ = [
    "audio_source_group",
    "prepare_audio_source",
    "reset_audio_source",
    "select_speed_per_env",
    "start_audio_source",
]


def start_audio_source(env: Any, cfg: AudioSourceCfg | None) -> None:
    """Construct the coordinator only for the explicit one-sensor opt-in."""
    env._audio_source_runtime = None
    env._audio_source_adapter = None
    if cfg is None:
        return
    observed = tuple(env.cfg.sensors.audio_observe)
    if observed != (cfg.sensor,):
        raise ValueError(
            "audio_source requires exactly one observed audio sensor named "
            f"{cfg.sensor!r}; found {list(observed)}"
        )
    sensor = env.scene[audio_entity_name(cfg.sensor)]
    device = cfg.device or env.device
    material, threshold = resolve_excitation_config(
        cfg.material,
        cfg.impulse_force_threshold_n,
        sensor.cfg.audio_material,
        sensor.cfg.impulse_force_threshold_n,
    )
    source = AudioSourceSimulator(
        int(env.num_envs),
        n_mels=int(sensor.cfg.n_mels),
        material=material,
        device=device,
        impulse_force_threshold_n=threshold,
    )
    adapter = _DeviceAudioInputs(env, sensor, source.device)
    env._audio_source_adapter = adapter
    env._audio_source_runtime = AudioStepRuntime(
        source, sensor, adapter, sensor_name=cfg.sensor
    )


def prepare_audio_source(env: Any) -> None:
    """Prepare the cached pre-step frame immediately before physics."""
    runtime = getattr(env, "_audio_source_runtime", None)
    if runtime is not None:
        runtime.prepare(int(env.sim.get_physics_step_count()))


def reset_audio_source(env: Any, env_ids: torch.Tensor) -> None:
    """Reset selected coordinator lanes after the upstream reset chain."""
    runtime = getattr(env, "_audio_source_runtime", None)
    if runtime is None:
        return
    mask = torch.zeros(
        int(env.num_envs), dtype=torch.bool, device=runtime.source.device
    )
    mask[env_ids] = True
    runtime.reset(mask)
    env._audio_source_adapter.reset(mask)


def audio_source_group(env: Any, name: str) -> torch.Tensor | None:
    """Return the native policy audio group from the prepared device view."""
    runtime = getattr(env, "_audio_source_runtime", None)
    if name != "audio" or runtime is None:
        return None
    prepare_audio_source(env)
    terms = _audio_terms(env)
    if len(terms) == 1:
        return runtime.view().unsqueeze(1)
    return torch.stack([runtime.view() for _ in terms], dim=1)


def _audio_terms(env: Any) -> tuple[str, ...]:
    groups = getattr(getattr(env, "spec", None), "observations", None)
    for group in getattr(groups, "groups", ()):
        if group.name == "audio":
            return tuple(str(term) for term in group.terms)
    return (runtime_sensor_name(env),)


def runtime_sensor_name(env: Any) -> str:
    """Return the single sensor binding for minimal policy environments."""
    return env._audio_source_runtime.sensor_name


def select_speed_per_env(velocity_speed, position_speed):
    """Select velocity or position fallback independently for every lane."""
    if velocity_speed is None:
        return position_speed
    if position_speed is None:
        return velocity_speed
    return _select_speed_backend(velocity_speed, position_speed)


def _select_speed_backend(velocity_speed, position_speed):
    if isinstance(velocity_speed, torch.Tensor):
        return torch.where(
            velocity_speed > 1.0e-6, velocity_speed, position_speed
        )
    velocity = np.asarray(velocity_speed)
    position = np.asarray(position_speed)
    return np.where(velocity > 1.0e-6, velocity, position).astype(np.float32)


class _DeviceAudioInputs:
    """Acquire pre-step device tensors and own velocity-fallback history."""

    def __init__(self, env: Any, sensor: Any, device: torch.device) -> None:
        self.env = env
        self.sensor = sensor
        self.device = device
        self._previous_position: torch.Tensor | None = None
        self._previous_valid: torch.Tensor | None = None

    def __call__(self, step_id: int) -> AudioStepInputs:
        del step_id
        return AudioStepInputs(
            force=self._force(),
            speed=self._speed(),
            dt=self._duration(),
            pose=self._pose(),
        )

    def reset(self, env_mask: torch.Tensor) -> None:
        """Discard selected history while retaining unselected positions."""
        if self._previous_position is None:
            return
        self._require_reset_mask(env_mask)
        selected = env_mask[:, None, None]
        self._previous_position.masked_fill_(selected, 0.0)
        self._previous_valid.masked_fill_(env_mask, False)

    def _require_reset_mask(self, env_mask: torch.Tensor) -> None:
        self._require_reset_tensor(env_mask)
        self._require_reset_location(env_mask)

    def _require_reset_tensor(self, env_mask: torch.Tensor) -> None:
        if not isinstance(env_mask, torch.Tensor):
            raise TypeError("env_mask must be a Torch tensor")
        if env_mask.dtype != torch.bool:
            raise TypeError("env_mask must have dtype torch.bool")

    def _require_reset_location(self, env_mask: torch.Tensor) -> None:
        if env_mask.device != self.device:
            raise ValueError(f"env_mask must be on {self.device}")
        if env_mask.shape != (int(self.env.num_envs),):
            raise ValueError("env_mask has an invalid shape")

    def _duration(self) -> float:
        return float(self.env.cfg.sim.dt) * float(self.env.cfg.decimation)

    def _pose(self) -> torch.Tensor:
        cfg = self.sensor.cfg
        return resolve_audio_poses_device(
            self.env,
            bind=cfg.bind,
            pos=cfg.pos,
            rot=cfg.rot,
            device=self.device,
        )

    def _force(self) -> torch.Tensor:
        native = getattr(self.env, "contact_force_per_env", None)
        if callable(native):
            return device_tensor(native(), self.device)
        return self._scene_force()

    def _scene_force(self) -> torch.Tensor:
        self._require_scene_force_source()
        scene = self.env.scene
        if "contact" not in scene:
            return torch.zeros(
                int(self.env.num_envs), dtype=torch.float32,
                device=self.device,
            )
        net = scene["contact"].data.net_forces_w
        if net is None:
            return torch.zeros(
                int(self.env.num_envs), dtype=torch.float32,
                device=self.device,
            )
        tensor = device_tensor(net, self.device)
        return tensor.norm(dim=-1).sum(dim=-1).reshape(self.env.num_envs)

    def _require_scene_force_source(self) -> None:
        pads = getattr(self.env.cfg.sensors, "tactile_observe", ())
        if pads:
            raise RuntimeError(
                "device audio source requires contact_force_per_env() "
                "when soft pads are declared"
            )

    def _speed(self) -> torch.Tensor:
        data = self.env.scene["robot"].data
        velocity_speed = self._velocity_speed(data)
        position_speed = self._position_speed(data)
        return self._select_speed(velocity_speed, position_speed)

    def _velocity_speed(self, data: Any) -> torch.Tensor | None:
        for name in (
            "body_link_lin_vel_w", "body_com_lin_vel_w", "body_lin_vel_w",
        ):
            velocity = getattr(data, name, None)
            if velocity is not None:
                return self._speed_from_velocity(velocity)
        return None

    def _speed_from_velocity(self, velocity: Any) -> torch.Tensor:
        tensor = device_tensor(velocity, self.device)
        return tensor.norm(dim=-1).amax(dim=-1).reshape(self.env.num_envs)

    def _position_speed(self, data: Any) -> torch.Tensor | None:
        position = getattr(data, "body_link_pos_w", None)
        if position is None:
            return None
        return self._speed_from_positions(position)

    def _speed_from_positions(self, value: Any) -> torch.Tensor:
        position = device_tensor(value, self.device)
        previous = self._previous_position
        valid = self._previous_valid
        self._previous_position = position.clone()
        self._previous_valid = torch.ones(
            position.shape[0], dtype=torch.bool, device=self.device
        )
        if previous is None or valid is None:
            return self._zero_speed()
        if previous.shape != position.shape:
            return self._zero_speed()
        delta = (position - previous).norm(dim=-1).amax(dim=-1)
        delta.masked_fill_(~valid, 0.0)
        return (delta / self._duration()).reshape(self.env.num_envs)

    def _select_speed(
        self,
        velocity_speed: torch.Tensor | None,
        position_speed: torch.Tensor | None,
    ) -> torch.Tensor:
        if velocity_speed is None:
            return self._fallback_speed(position_speed)
        if position_speed is None:
            return velocity_speed
        return select_speed_per_env(velocity_speed, position_speed)

    def _fallback_speed(
        self, position_speed: torch.Tensor | None
    ) -> torch.Tensor:
        if position_speed is None:
            return self._zero_speed()
        return position_speed

    def _zero_speed(self) -> torch.Tensor:
        return torch.zeros(
            int(self.env.num_envs), dtype=torch.float32, device=self.device
        )
