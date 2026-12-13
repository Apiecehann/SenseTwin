"""Cache one pre-step source frame and sampler view per reset generation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from sensetwin.sim.audio.source import AudioSourceFrame, AudioSourceSimulator

__all__ = ["AudioStepInputs", "AudioStepRuntime"]


@dataclass(frozen=True)
class AudioStepInputs:
    """Device-resident inputs for the state before one physics step."""

    force: torch.Tensor
    speed: torch.Tensor
    dt: float | torch.Tensor
    pose: torch.Tensor
    env_mask: torch.Tensor | None = None


class AudioStepRuntime:
    """Coordinate one source and sensor without implicit host copies."""

    def __init__(
        self,
        source: AudioSourceSimulator,
        sensor: Any,
        input_provider: Callable[[int], AudioStepInputs],
        *,
        sensor_name: str,
    ) -> None:
        self.source = source
        self.sensor = sensor
        self.sensor_name = str(sensor_name)
        self._input_provider = input_provider
        self._generation = source.generation
        self._key: tuple[int, int] | None = None
        self._frame: AudioSourceFrame | None = None
        self._view: torch.Tensor | None = None
        self._prepared_step_id: int | None = None
        self._pending_reset_mask: torch.Tensor | None = None

    @property
    def key(self) -> tuple[int, int] | None:
        """Return the prepared `(step_id, generation)` key, if any."""
        return self._key

    def prepare(self, step_id: int) -> AudioSourceFrame:
        """Prepare once; duplicate keys never recompute or sample."""
        _step_id(step_id)
        self._synchronize_generation()
        key = (step_id, self.source.generation)
        if key == self._key:
            assert self._frame is not None
            return self._frame
        inputs = self._input_provider(step_id)
        env_mask = self._prepare_mask(step_id, inputs.env_mask)
        frame = self.source.update(
            inputs.force, inputs.speed, inputs.dt, inputs.pose,
            step_id, env_mask,
        )
        view = self.sensor.ingest_device(frame)
        self._key = key
        self._frame = frame
        self._view = view
        self._prepared_step_id = step_id
        self._pending_reset_mask = None
        return frame

    def _prepare_mask(
        self, step_id: int, provider_mask: torch.Tensor | None
    ) -> torch.Tensor | None:
        pending = self._pending_reset_mask
        if pending is None or step_id != self._prepared_step_id:
            return provider_mask
        if provider_mask is None:
            return pending
        return provider_mask & pending

    def view(self) -> torch.Tensor:
        """Return the prepared device view without preparing or copying it."""
        self._synchronize_generation()
        if self._view is None:
            raise RuntimeError("audio source step has not been prepared")
        return self._view

    def reset(self, env_mask: torch.Tensor) -> None:
        """Clear source and sampler rows together; invalidate cached views."""
        generation = self.source.generation
        self.source.reset(env_mask)
        if self.source.generation == generation:
            return
        self.source.consume_reset_mask()
        self.sensor.reset_device(env_mask)
        self._reset_provider(env_mask)
        self._generation = self.source.generation
        self._accumulate_pending(env_mask)
        self._invalidate()

    def _accumulate_pending(self, env_mask: torch.Tensor) -> None:
        if self._pending_reset_mask is None:
            self._pending_reset_mask = env_mask.clone()
        else:
            self._pending_reset_mask = self._pending_reset_mask | env_mask

    def _synchronize_generation(self) -> None:
        if self.source.generation == self._generation:
            return
        mask = self.source.consume_reset_mask()
        self.sensor.reset_device(mask)
        self._reset_provider(mask)
        self._accumulate_pending(mask)
        self._generation = self.source.generation
        self._invalidate()

    def _reset_provider(self, env_mask: torch.Tensor) -> None:
        reset = getattr(self._input_provider, "reset", None)
        if callable(reset):
            reset(env_mask)

    def _invalidate(self) -> None:
        self._key = None
        self._frame = None
        self._view = None


def _step_id(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("step_id must be a non-negative integer")
    return value
