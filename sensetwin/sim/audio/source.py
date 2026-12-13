"""Optional device-resident vibration/audio source simulation.

This stage shares excitation formulas with the online sensor but publishes a
linear source spectrum. Sampling rings, Log-Mel and observations belong to the
sensor stage.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from sensetwin.sim.audio.excitation import (
    excitation,
    friction_spectrum,
    linear_spectrum,
    normalize_duration,
    resolve_excitation_config,
    sanitize_excitation,
    step_energy,
)
from sensetwin.sim.audio.materials import (
    material_spectrum,
    mel_center_freqs,
)

__all__ = ["AudioSourceFrame", "AudioSourceSimulator"]


def _require_tensor(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a Torch tensor")


def _positive_int(name: str, value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _resolve_device(device: str | torch.device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


@dataclass
class AudioSourceFrame:
    """Latest source values, valid until the next update or reset."""

    force: torch.Tensor
    speed: torch.Tensor
    impulse: torch.Tensor
    activity: torch.Tensor
    energy: torch.Tensor
    spectrum: torch.Tensor
    pose: torch.Tensor
    step_id: int
    valid_mask: torch.Tensor
    generation: int


class AudioSourceSimulator:
    """Simulate optional source excitation on a fixed Torch device."""

    def __init__(
        self,
        num_envs: int,
        n_mels: int = 64,
        material: str = "plastic_hard_2",
        device: str | torch.device = "cuda",
        impulse_force_threshold_n: float = 0.65,
    ) -> None:
        self.num_envs = _positive_int("num_envs", num_envs)
        self.n_mels = _positive_int("n_mels", n_mels)
        self.material, self.impulse_force_threshold_n = (
            resolve_excitation_config(
                material, impulse_force_threshold_n,
                "plastic_hard_2", 0.65,
            )
        )
        self.device = _resolve_device(device)
        freqs = mel_center_freqs(n_mels)
        spectrum, decay = material_spectrum(freqs, self.material)
        self._material_spectrum = torch.as_tensor(
            spectrum, dtype=torch.float32, device=self.device
        )
        self._friction_spectrum = friction_spectrum(
            n_mels, torch, dtype=torch.float32, device=self.device
        )
        self._decay = float(decay)
        self.prev_force = torch.zeros(
            num_envs, dtype=torch.float32, device=self.device
        )
        self.energy = torch.zeros_like(self.prev_force)
        self.last_step_id: int | None = None
        self.generation = 0
        self._reset_mask = torch.zeros(
            num_envs, dtype=torch.bool, device=self.device
        )
        self._frame = self._empty_frame()

    @property
    def frame(self) -> AudioSourceFrame:
        """Return the latest frame without creating a historical copy."""
        return self._frame
    def consume_reset_mask(self) -> torch.Tensor:
        """Return and clear resets accumulated since the last consumption."""
        mask = self._reset_mask.clone()
        self._reset_mask.zero_()
        return mask

    def _empty_frame(self) -> AudioSourceFrame:
        scalar = dict(dtype=torch.float32, device=self.device)
        zeros = torch.zeros
        return AudioSourceFrame(
            force=zeros(self.num_envs, **scalar),
            speed=zeros(self.num_envs, **scalar),
            impulse=zeros(self.num_envs, **scalar),
            activity=zeros(self.num_envs, **scalar),
            energy=zeros(self.num_envs, **scalar),
            spectrum=zeros((self.num_envs, self.n_mels), **scalar),
            pose=torch.zeros((self.num_envs, 7), **scalar),
            step_id=-1,
            valid_mask=torch.zeros(
                self.num_envs, dtype=torch.bool, device=self.device
            ),
            generation=self.generation,
        )

    def update(
        self,
        force: torch.Tensor,
        speed: torch.Tensor,
        dt: float | torch.Tensor,
        pose: torch.Tensor,
        step_id: int,
        env_mask: torch.Tensor | None = None,
    ) -> AudioSourceFrame:
        """Advance valid environments once for a new integer step id."""
        if type(step_id) is not int or step_id < 0:
            raise ValueError("step_id must be a non-negative integer")
        if step_id == self.last_step_id:
            return self._frame
        force = self._sanitized_vector("force", force)
        speed = self._sanitized_vector("speed", speed)
        duration = self._duration(dt)
        pose, valid = self._pose_and_mask(pose, env_mask)
        impulse, activity = self._excitation(force, speed)
        self._commit(force, speed, duration, pose, valid, impulse, activity)
        self.last_step_id = step_id
        self._frame.step_id = step_id
        return self._frame

    def reset(self, env_mask: torch.Tensor) -> None:
        """Clear selected source state and accumulate their reset mask."""
        mask = self._mask(env_mask)
        if not bool(mask.any()):
            return
        zero = torch.zeros_like(self.prev_force)
        self.prev_force.copy_(torch.where(mask, zero, self.prev_force))
        self.energy.copy_(torch.where(mask, zero, self.energy))
        self._reset_mask |= mask
        self._reset_frame(mask)
        self.last_step_id = None
        self.generation += 1
        self._frame.generation = self.generation
    def _sanitized_vector(
        self, name: str, value: torch.Tensor
    ) -> torch.Tensor:
        tensor = self._tensor(name, value, ((self.num_envs,), ()))
        vector = tensor.reshape(-1).expand(self.num_envs)
        return sanitize_excitation(vector, torch)

    def _duration(self, value: float | torch.Tensor) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            tensor = self._tensor("dt", value, ((self.num_envs,), ()))
            duration = tensor.reshape(-1).expand(self.num_envs)
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError("dt must be a float or Torch tensor")
            duration = torch.full(
                (self.num_envs,), float(value),
                dtype=torch.float32, device=self.device,
            )
        return normalize_duration(duration, torch)

    def _pose_and_mask(
        self, pose: torch.Tensor, env_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tensor = self._tensor("pose", pose, ((self.num_envs, 7),))
        valid = self._mask(env_mask) & torch.isfinite(tensor).all(dim=1)
        return torch.where(valid[:, None], tensor, 0.0), valid

    def _excitation(
        self, force: torch.Tensor, speed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return excitation(
            force, speed, self.prev_force,
            self.impulse_force_threshold_n, torch,
        )

    def _commit(
        self,
        force: torch.Tensor,
        speed: torch.Tensor,
        duration: torch.Tensor,
        pose: torch.Tensor,
        valid: torch.Tensor,
        impulse: torch.Tensor,
        activity: torch.Tensor,
    ) -> None:
        driven = step_energy(
            self.energy, impulse, activity, duration, self._decay, torch
        )
        next_energy = torch.where(valid, driven, self.energy)
        next_force = torch.where(valid, force, self.prev_force)
        energy = torch.where(valid, next_energy, 0.0)
        activity = torch.where(valid, activity, 0.0)
        spectrum = self._linear_spectrum(energy, activity)
        self.energy.copy_(next_energy)
        self.prev_force.copy_(next_force)
        self._publish(
            force, speed, pose, valid, impulse, activity, energy, spectrum
        )
    def _linear_spectrum(
        self, energy: torch.Tensor, activity: torch.Tensor
    ) -> torch.Tensor:
        return linear_spectrum(
            energy, activity, self._material_spectrum,
            self._friction_spectrum, torch,
        )

    def _publish(
        self,
        force: torch.Tensor,
        speed: torch.Tensor,
        pose: torch.Tensor,
        valid: torch.Tensor,
        impulse: torch.Tensor,
        activity: torch.Tensor,
        energy: torch.Tensor,
        spectrum: torch.Tensor,
    ) -> None:
        zero = torch.zeros_like(force)
        self._frame.force.copy_(torch.where(valid, force, zero))
        self._frame.speed.copy_(torch.where(valid, speed, zero))
        self._frame.impulse.copy_(torch.where(valid, impulse, zero))
        self._frame.activity.copy_(activity)
        self._frame.energy.copy_(energy)
        self._frame.spectrum.copy_(torch.where(valid[:, None], spectrum, 0.0))
        self._frame.pose.copy_(pose)
        self._frame.valid_mask.copy_(valid)
        self._frame.generation = self.generation

    def _reset_frame(self, mask: torch.Tensor) -> None:
        for tensor in (
            self._frame.force, self._frame.speed, self._frame.impulse,
            self._frame.activity, self._frame.energy,
        ):
            tensor.masked_fill_(mask, 0.0)
        self._frame.spectrum.masked_fill_(mask[:, None], 0.0)
        self._frame.pose.masked_fill_(mask[:, None], 0.0)
        self._frame.valid_mask.masked_fill_(mask, False)
    def _mask(self, value: torch.Tensor | None) -> torch.Tensor:
        if value is None:
            return torch.ones(
                self.num_envs, dtype=torch.bool, device=self.device
            )
        return self._tensor("env_mask", value, ((self.num_envs,),))

    def _tensor(
        self,
        name: str,
        value: torch.Tensor,
        shapes: tuple[tuple[int, ...], ...],
    ) -> torch.Tensor:
        _require_tensor(name, value)
        expected = torch.bool if name == "env_mask" else torch.float32
        if value.dtype != expected:
            raise TypeError(f"{name} must have dtype {expected}")
        self._require_device(name, value)
        self._require_shape(name, value, shapes)
        return value

    def _require_device(self, name: str, value: torch.Tensor) -> None:
        if value.device != self.device:
            raise ValueError(f"{name} must be on {self.device}")

    def _require_shape(
        self,
        name: str,
        value: torch.Tensor,
        shapes: tuple[tuple[int, ...], ...],
    ) -> None:
        if tuple(value.shape) not in shapes:
            shape = tuple(value.shape)
            raise ValueError(f"{name} has an invalid shape {shape}")
