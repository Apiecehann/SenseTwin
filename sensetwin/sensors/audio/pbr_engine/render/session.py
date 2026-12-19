"""Bounded-window render sessions with explicit modal state and PCM commit."""
from __future__ import annotations

import hashlib
from copy import copy, deepcopy
from pathlib import Path

import numpy as np

from .metrics import MetricsReducer
from .manifest import RenderManifest, build_manifest, update_metadata
from .pcm import OrderedPCMWriter
from .session_utils import (
    _channels, _require_shape, _tail_events, _validate_seek, _zero_tail_drives,
)

CORE_S = 1.0
WINDOW_BUDGET_S = 8.0


class RenderSession:
    """Carry absolute time and fixed bank state across consecutive windows."""

    def __init__(self, renderer, pcm_path, *, sample_rate: int = 48000,
                 channels: int = 2) -> None:
        self.renderer = renderer
        self.pcm_path = Path(pcm_path)
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.position = 0
        self.window_count = 0
        self.modal_state = {}
        self.metrics = MetricsReducer()
        self.stopped = False
        self.state_checksum = ""
        self._energy_cursor = {}
        self.event_count = 0
        self.friction_chunk_count = 0
        self.metadata = {}
        self.statistical = None
        self.statistical_friction = False
        self._activity_cursor = (0, 0)

    def trial_core(self):
        """Isolate mutable solve state while sharing prepared assets."""
        trial = copy(self)
        trial.renderer = copy(self.renderer)
        if hasattr(self.renderer, "modal_state"):
            trial.renderer.modal_state = deepcopy(self.renderer.modal_state)
            trial.modal_state = trial.renderer.modal_state
        if hasattr(self.renderer, "_stream_energy"):
            trial.renderer._stream_energy = self.renderer._stream_energy.copy()
        trial.metadata = deepcopy(self.metadata)
        trial.metrics = copy(self.metrics)
        trial.metrics.impact_direct = deepcopy(self.metrics.impact_direct)
        return trial

    def accept_core(self, trial):
        """Preserve callers' references to the live session and renderer."""
        vars(self.renderer).update(vars(trial.renderer))
        trial.renderer = self.renderer
        vars(self).update(vars(trial))

    def begin(self) -> OrderedPCMWriter:
        return OrderedPCMWriter(
            self.pcm_path, self.channels, self.sample_rate)

    def render_window(self, observation, start_sample: int, *,
                      pre_roll_samples: int = 0,
                      core_count: int | None = None) -> np.ndarray:
        """Render one bounded observation at an absolute sample boundary."""
        self._validate_window(observation, start_sample)
        self.metrics.configure_impact_owners(_scene_owner_count(observation))
        self._configure_window(observation, pre_roll_samples, core_count)
        observation = self._core_events(observation)
        audio, meta = self.renderer.render_stream_window(observation)
        self.metrics.record_impact_direct(meta.get("impact_direct"))
        self.metrics.record_impact_clusters(meta.get("impact_clusters"))
        update_metadata(self, meta)
        self.modal_state = getattr(
            self.renderer, "modal_state", self.modal_state)
        self._update_state(observation, start_sample)
        self.window_count += 1
        return self._trim_core(audio, observation)

    def render_core(self, observation, start_sample: int, *,
                    core_count: int = 1600) -> np.ndarray:
        """Render only the current core, without pre-roll or tail waiting."""
        count = int(core_count)
        if count <= 0 or count > observation.n_samples:
            raise ValueError("core_count must fit the observation")
        return self.render_window(observation, start_sample, core_count=count)

    def render_silent_window(self, core_count: int) -> np.ndarray:
        """Commit one proven-silent window without invoking source plans."""
        self._require_running()
        count = int(core_count)
        if count <= 0:
            raise ValueError("silent window count must be positive")
        self.window_count += 1
        if hasattr(self.renderer, "_stream_batch_count"):
            self.renderer._stream_batch_count += 1
        return np.zeros((self.channels, count), dtype=np.float32)

    def _validate_window(self, observation, start_sample) -> None:
        self._require_running()
        if start_sample != self.position:
            raise ValueError("render windows must be consecutive")
        if observation.n_samples > self.max_window_samples:
            raise ValueError("render window exceeds fixed memory budget")

    def _require_running(self) -> None:
        if self.stopped:
            raise RuntimeError("render session is stopped")

    def _configure_window(self, observation, pre_roll, core_count) -> None:
        observation._stream_pre_roll = int(pre_roll)
        observation._stream_core_count = int(
            observation.n_samples - pre_roll if core_count is None
            else core_count)
        stop = pre_roll + observation._stream_core_count
        observation._stream_span = (pre_roll, stop)

    def _trim_core(self, audio, observation):
        first = observation._stream_pre_roll
        count = getattr(observation, "_stream_core_count", None)
        if count is None:
            count = observation.n_samples - first
        values = _channels(audio)[:, first:first + count]
        _require_shape(values, (self.channels, count))
        return values

    def _core_events(self, observation):
        events = getattr(observation, "events", None)
        if events is None:
            return observation
        first = observation._stream_pre_roll / self.sample_rate
        stop = first + observation._stream_core_count / self.sample_rate
        selected = tuple(event for event in events
                         if first <= event.time_s < stop)
        if len(selected) == len(events):
            return observation
        window = copy(observation)
        window.events = selected
        return window

    def flush_tail(self, observation) -> np.ndarray:
        """Render final unforced decay after the final core boundary."""
        first = getattr(observation, "_stream_pre_roll", 0)
        first += getattr(observation, "_stream_core_count", 0)
        count = observation.n_samples - first
        tail = copy(observation)
        _zero_tail_drives(tail, first)
        tail.events = _tail_events(tail, first, self.sample_rate)
        tail._stream_pre_roll = first
        tail._stream_core_count = count
        tail._stream_span = (first, observation.n_samples)
        audio, _meta = self.renderer.render_stream_window(tail)
        self.modal_state = getattr(
            self.renderer, "modal_state", self.modal_state)
        self._update_state(tail, self.position)
        return self._trim_core(audio, tail)

    @property
    def max_window_samples(self) -> int:
        return int(WINDOW_BUDGET_S * self.sample_rate)

    def seek(self, sample: int, *, state: dict | None = None) -> None:
        """Reset output position; caller must replay pre-roll into state."""
        _validate_seek(sample, state)
        self.position = int(sample)
        self.modal_state = {} if state is None else dict(state)
        if hasattr(self.renderer, "modal_state"):
            self.renderer.modal_state = self.modal_state
        self.state_checksum = self.checksum()

    def stop(self) -> None:
        self.stopped = True
        self._clear_radiation_cache()

    def restart(self) -> None:
        self.seek(0)
        self._clear_radiation_cache()
        if hasattr(self.renderer, "modal_state"):
            self.renderer.modal_state = {}
        self.stopped = False
        self.metrics = MetricsReducer()
        self.window_count = 0
        self.event_count = 0
        self.friction_chunk_count = 0
        self._energy_cursor = {}
        self.metadata = {}
        self._activity_cursor = (0, 0)

    def _clear_radiation_cache(self) -> None:
        from ..physics.radiation_batch_cache import clear_cache

        clear_cache()
        clear = getattr(self.renderer, "_clear_compilation_cache", None)
        if clear is not None:
            clear()

    def checksum(self) -> str:
        digest = hashlib.sha256()
        for key in sorted(self.modal_state):
            values = np.ascontiguousarray(self.modal_state[key], "<f8")
            digest.update(str(key).encode("utf-8"))
            digest.update(values.tobytes())
        self.state_checksum = digest.hexdigest()
        return self.state_checksum

    def _update_state(self, observation, start_sample: int) -> None:
        self.checksum()


def run_streaming_render(apply_manifest, pcm_path, *, renderer=None
                          ) -> RenderManifest:
    """Load the driver lazily to avoid a session/driver import cycle."""
    from sensetwin.learning.visualization.render_driver import (
        run_streaming_render as _run_streaming_render,
    )
    return _run_streaming_render(apply_manifest, pcm_path, renderer=renderer)


def _scene_owner_count(observation) -> int | None:
    objects = getattr(observation, "group_objects", ())
    return len(objects) if objects else None
