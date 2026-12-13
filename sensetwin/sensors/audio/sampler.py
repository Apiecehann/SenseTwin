"""Device-resident source-frame ring and online Log-Mel sampling."""
from __future__ import annotations

import torch

from sensetwin.sim.audio import AudioSourceFrame

__all__ = ["AudioDeviceSamplerMixin", "AudioMelSampler"]


def _positive_int(name: str, value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _resolve_device(device: str | torch.device) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


def _step_id(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("step_id must be a non-negative integer")
    return value


def _require_tensor(name: str, value: torch.Tensor) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a Torch tensor")


def _require_dtype(
    name: str, value: torch.Tensor, dtype: torch.dtype
) -> None:
    if value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")


def _require_device(
    name: str, value: torch.Tensor, device: torch.device
) -> None:
    if value.device != device:
        raise ValueError(f"{name} must be on {device}")


def _require_shape(
    name: str, value: torch.Tensor, shape: tuple[int, ...]
) -> None:
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} has an invalid shape {tuple(value.shape)}")


def _tensor(
    name: str,
    value: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    _require_tensor(name, value)
    _require_dtype(name, value, dtype)
    _require_device(name, value, device)
    _require_shape(name, value, shape)
    return value


class AudioMelSampler:
    """Sample a causal Log-Mel ring from source frames on one Torch device."""

    def __init__(
        self,
        num_envs: int,
        n_mels: int = 64,
        n_frames: int = 16,
        device: str | torch.device = "cuda",
    ) -> None:
        self.num_envs = _positive_int("num_envs", num_envs)
        self.n_mels = _positive_int("n_mels", n_mels)
        self.n_frames = _positive_int("n_frames", n_frames)
        self.device = _resolve_device(device)
        self.config = (self.num_envs, self.n_mels, self.n_frames)
        self.ring = torch.full(
            self.config, -8.0, dtype=torch.float32, device=self.device
        )
        self.last_step_id: int | None = None
        self.generation = 0
        self._frame_generation: int | None = None
        self._output: torch.Tensor | None = None

    @property
    def output(self) -> torch.Tensor:
        """Return the current ring view, valid until the next sample/reset."""
        if self._output is None:
            self._output = self.ring.unsqueeze(-1)
        return self._output

    def sample(self, frame: AudioSourceFrame) -> torch.Tensor:
        """Advance valid environments once for a new source step id."""
        if not isinstance(frame, AudioSourceFrame):
            raise TypeError("frame must be an AudioSourceFrame")
        step_id = _step_id(frame.step_id)
        if (
            step_id == self.last_step_id
            and frame.generation == self._frame_generation
        ):
            return self.output
        spectrum, valid = self._frame_tensors(frame)
        mel = self._log_mel(spectrum)
        self._output = None
        self.ring[valid, :, :-1] = self.ring[valid, :, 1:]
        self.ring[valid, :, -1] = mel[valid]
        self.last_step_id = step_id
        self._frame_generation = frame.generation
        return self.output

    def reset(self, env_mask: torch.Tensor) -> None:
        """Clear selected ring rows and invalidate the duplicate-step guard."""
        mask = _tensor(
            "env_mask", env_mask, (self.num_envs,), torch.bool, self.device
        )
        self.ring.masked_fill_(mask[:, None, None], -8.0)
        self.last_step_id = None
        self._frame_generation = None
        self.generation += 1
        self._output = None

    def _frame_tensors(
        self, frame: AudioSourceFrame
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spectrum = _tensor(
            "spectrum", frame.spectrum, (self.num_envs, self.n_mels),
            torch.float32, self.device,
        )
        valid = _tensor(
            "valid_mask", frame.valid_mask, (self.num_envs,),
            torch.bool, self.device,
        )
        return spectrum, valid

    @staticmethod
    def _log_mel(spectrum: torch.Tensor) -> torch.Tensor:
        floor = spectrum.clamp_min(1.0e-8)
        return (2.0 * torch.log10(floor)).clamp(min=-8.0, max=0.0)


class AudioDeviceSamplerMixin:
    """Lazy device-sampler entry points shared by the audio sensor."""

    _device_sampler: AudioMelSampler | None = None

    def ingest_device(self, frame: AudioSourceFrame) -> torch.Tensor:
        """Sample one source frame into the device-resident Log-Mel ring."""
        return self._sampler(frame).sample(frame)

    def frames_mel_device(self) -> torch.Tensor:
        """Return the current device-resident Log-Mel view."""
        return self._sampler().output

    def reset_device(self, env_mask: torch.Tensor | None = None) -> None:
        """Reset selected device-sampler rows, defaulting to all rows."""
        sampler = self._sampler()
        if env_mask is None:
            env_mask = torch.ones(
                sampler.num_envs, dtype=torch.bool, device=sampler.device
            )
        sampler.reset(env_mask)

    def _sampler(
        self, frame: AudioSourceFrame | None = None
    ) -> AudioMelSampler:
        config = (
            int(self._num_envs), int(self.cfg.n_mels), int(self.cfg.n_frames)
        )
        sampler = self._device_sampler
        if sampler is None:
            sampler = AudioMelSampler(
                *config, device=self._sampler_device(frame)
            )
            self._device_sampler = sampler
        else:
            self._check_sampler(sampler, config, frame)
        return sampler

    def _check_sampler(
        self,
        sampler: AudioMelSampler,
        config: tuple[int, int, int],
        frame: AudioSourceFrame | None,
    ) -> None:
        if sampler.config != config:
            raise ValueError("audio sensor sampler configuration changed")
        device = self._sampler_device(frame, sampler.device)
        if sampler.device != device:
            raise ValueError("audio sensor sampler device changed")

    def _sampler_device(
        self, frame: AudioSourceFrame | None,
        fallback: torch.device | None = None,
    ) -> torch.device:
        if frame is not None:
            return self._frame_device(frame)
        return self._sensor_device(fallback)

    def _sensor_device(
        self, fallback: torch.device | None = None
    ) -> torch.device:
        device = getattr(self, "_device", None)
        if device is not None:
            return _resolve_device(device)
        if fallback is not None:
            return fallback
        raise RuntimeError("device sampler requires an initialized sensor")

    def _frame_device(self, frame: AudioSourceFrame) -> torch.device:
        if not isinstance(frame, AudioSourceFrame):
            raise TypeError("frame must be an AudioSourceFrame")
        device = frame.spectrum.device
        expected = getattr(self, "_device", None)
        if expected is not None and device != _resolve_device(expected):
            raise ValueError(
                f"spectrum must be on {_resolve_device(expected)}"
            )
        return device
