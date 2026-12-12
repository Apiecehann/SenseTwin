"""Validated listener tracks and direct free-field source propagation."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cached_property
import math

import numpy as np

from ..core.acoustic_frame import AcousticFrame
from ..core.constants import C_AIR, SR
from ..core.microphone import MicrophoneFrame, MicrophonePose, MicrophoneSpec
from .coordinates import group_positions, group_quaternions, nonidentity_frame

active_listener: ContextVar["ListenerContext | None"] = ContextVar(
    "active_listener", default=None)


def current_listener():
    """Read the active listener for collaborating render kernels."""
    return active_listener.get()

@dataclass(frozen=True)
class ListenerContext:
    """One microphone's sample-aligned world pose and motion statement."""

    spec: MicrophoneSpec
    positions: np.ndarray
    quaternions: np.ndarray
    moving: bool
    start_sample: int = 0
    _parent_context: ListenerContext | None = field(
        default=None, compare=False, repr=False, kw_only=True)
    _static_positions: bool = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "_static_positions", bool(
            len(pos := self.positions) and np.all(pos == pos[0])))

    @cached_property
    def position_bounds(self):
        """Cache full-track bounds once for all per-bank render windows."""
        values = np.asarray(self.positions, dtype=float)
        if values.ndim != 2 or values.shape[1] != 3 or not len(values):
            return None
        if not np.all(np.isfinite(values)):
            return None
        return np.min(values, axis=0), np.max(values, axis=0)

    def replace_window(self, positions, quaternions, start_sample, moving):
        return replace(self, positions=positions, quaternions=quaternions,
                       start_sample=start_sample, moving=moving,
                       _parent_context=self._parent_context or self)

    def window(self, start: int, stop: int):
        from .windows import listener_window
        return listener_window(self, start, stop)

    def receiver_at(self, times):
        """World receiver position at arbitrary retarded evaluation times."""
        from .windows import _sample_axis
        values = np.asarray(times, dtype=float)
        if self._parent_context is not None:
            return self._parent_context.receiver_at(values)
        if self._static_positions:
            return np.broadcast_to(self.positions[0], values.shape + (3,))
        samples = values * SR - self.start_sample
        axis = _sample_axis(len(self.positions))
        return np.stack([
            np.interp(samples, axis, self.positions[:, component])
            for component in range(3)
        ], axis=-1)


@dataclass(frozen=True)
class ListenerTrack:
    """All microphone contexts in their declared output order."""

    contexts: tuple[ListenerContext, ...]

    @property
    def moving(self) -> bool:
        return any(context.moving for context in self.contexts)


def build_listener_track(specs, frames, n_samples: int, duration_s: float,
                         acoustic_frame: AcousticFrame | None = None
                         ) -> ListenerTrack:
    """Validate and interpolate microphones in acoustic group coordinates."""
    frame = nonidentity_frame(acoustic_frame)
    microphones = _specs(specs)
    if not microphones:
        if tuple(frames):
            raise ValueError("microphone_frames require microphones")
        return ListenerTrack(())
    samples = _sample_count(n_samples, duration_s)
    keyframes = _frames(frames, len(microphones), duration_s)
    contexts = tuple(
        _context(spec, index, keyframes, samples, duration_s, frame)
        for index, spec in enumerate(microphones)
    )
    return ListenerTrack(contexts)


def _specs(specs) -> tuple[MicrophoneSpec, ...]:
    try:
        values = tuple(specs)
    except TypeError as error:
        raise ValueError("microphones must be a sequence") from error
    _require_specs(values)
    ids = [value.id for value in values]
    if len(ids) != len(set(ids)):
        raise ValueError("microphone ids must be unique")
    return values


def _require_specs(values):
    if not all(isinstance(value, MicrophoneSpec) for value in values):
        raise ValueError("microphones must contain MicrophoneSpec values")


def _frames(frames, count: int, duration_s: float):
    values = _frame_sequence(frames)
    times = np.array([value.time_s for value in values], dtype=float)
    _validate_frame_times(times)
    if not _covers(times, duration_s):
        raise ValueError("microphone_frames must cover [0, duration]")
    for frame in values:
        _validate_frame(frame, count)
    return values


def _frame_sequence(frames):
    try:
        values = tuple(frames)
    except TypeError as error:
        raise ValueError("microphone_frames must be a sequence") from error
    if not values:
        raise ValueError("microphone_frames must cover [0, duration]")
    _require_frames(values)
    return values


def _require_frames(values):
    if not all(isinstance(value, MicrophoneFrame) for value in values):
        raise ValueError(
            "microphone_frames must contain MicrophoneFrame values")


def _validate_frame_times(times):
    if not np.all(np.isfinite(times)):
        raise ValueError("microphone frame times must be finite")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("microphone frame times must be sorted and unique")


def _validate_frame(frame, count):
    if len(frame.poses) != count:
        raise ValueError("microphone frame pose counts must align with specs")
    for pose in frame.poses:
        _validate_pose(pose)


def _covers(times: np.ndarray, duration_s: float) -> bool:
    tolerance = 1.0e-12
    return bool(abs(times[0]) <= tolerance
                and abs(times[-1] - duration_s) <= tolerance)


def _sample_count(n_samples: int, duration_s: float) -> int:
    if isinstance(n_samples, bool) or not isinstance(n_samples, int):
        raise ValueError("n_samples must be an integer")
    _positive_clip(n_samples, duration_s)
    _aligned_samples(n_samples, duration_s)
    return n_samples


def _positive_clip(n_samples, duration_s):
    if n_samples <= 0:
        raise ValueError("listener sample count must be positive")
    if not math.isfinite(duration_s) or duration_s < 0:
        raise ValueError("listener duration must be finite and non-negative")


def _aligned_samples(n_samples, duration_s):
    if abs(n_samples / SR - duration_s) > 0.5 / SR:
        raise ValueError("n_samples must align with duration at 48 kHz")


def _validate_pose(pose: MicrophonePose) -> None:
    _validate_position(pose.position)
    _validate_quaternion(pose.quaternion_xyzw)


def _validate_position(position):
    values = np.asarray(position, dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise ValueError("microphone positions must be finite triples")


def _validate_quaternion(quaternion):
    values = np.asarray(quaternion, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError("microphone quaternions must be finite quadruples")
    if abs(np.linalg.norm(values) - 1.0) > 1.0e-9:
        raise ValueError("microphone quaternions must have unit norm")


def _context(spec, index, frames, n_samples: int, duration_s: float,
             acoustic_frame):
    from .windows import interpolate_quaternions

    times = np.array([frame.time_s for frame in frames])
    positions = np.array([frame.poses[index].position for frame in frames])
    positions = group_positions(positions, acoustic_frame)
    quaternions = np.array([
        frame.poses[index].quaternion_xyzw for frame in frames])
    quaternions = group_quaternions(quaternions, acoustic_frame)
    _check_subsonic(positions, times)
    samples = np.arange(n_samples) / SR
    sampled_positions = _interpolate_positions(samples, times, positions)
    sampled_quaternions = interpolate_quaternions(
        samples, times, quaternions)
    moving = bool(np.any(sampled_positions != positions[0])
                  or np.any(sampled_quaternions != quaternions[0]))
    if duration_s == 0: moving = False
    return ListenerContext(spec, sampled_positions, sampled_quaternions, moving)


def _check_subsonic(positions: np.ndarray, times: np.ndarray) -> None:
    speeds = np.linalg.norm(np.diff(positions, axis=0), axis=1) / np.diff(times)
    if np.any(speeds > C_AIR * (1.0 + 1.0e-12)):
        raise ValueError("microphone motion must remain subsonic")


def _interpolate_positions(samples, times, values):
    return np.column_stack([
        np.interp(samples, times, values[:, axis]) for axis in range(3)])


def listener_gain(bank):
    """The active static listener's directly retargeted complex modal gain."""
    listener, source = _listener_source(bank, "listener_gain")
    gains = np.asarray(source.gain(listener.positions[0]), dtype=complex)
    if gains.shape != (len(bank.frequency_hz),):
        raise ValueError("listener gain must align with modal modes")
    if not np.all(np.isfinite(gains)):
        raise ValueError("listener gain must be finite")
    return gains


def listener_gain_track(bank, n: int, positions=None, context=None):
    """The active listener's complex modal gain at every audio sample."""
    from .windows import receiver_sampler

    listener, source = _listener_source(bank, "listener_gain_track", context)
    positions = listener.positions if positions is None else positions
    receiver_at = receiver_sampler(listener)
    gains = np.asarray(source.gain_track(
        positions, receiver_at, SR), dtype=complex)
    return _checked_gains(gains, len(bank.frequency_hz), n)


def _checked_gains(gains, modes: int, n: int):
    if gains.shape == (modes * n,):
        gains = gains.reshape(modes, n)
    if gains.shape != (modes, n) or not np.all(np.isfinite(gains)):
        raise ValueError(
            "listener gain track must align with modes and samples")
    return gains


def _listener_source(bank, operation, context=None):
    listener = context or active_listener.get()
    if listener is None:
        raise RuntimeError(f"{operation} requires an active listener")
    source = getattr(bank, "radiation_source", None)
    if source is None:
        raise ValueError("A listener requires a resolved radiation source")
    return listener, source


def __getattr__(name):
    """Lazily expose propagation and interpolation compatibility helpers."""
    windows = {"_sample_axis": "_sample_axis",
               "_interpolate_quaternions": "interpolate_quaternions",
               "_slerp": "slerp"}
    if name in windows:
        from . import windows as window_module
        return getattr(window_module, windows[name])
    if name in {
        "register_source_position", "listener_distance_scale",
        "listener_event_arrival", "listener_event_distance_scale",
        "propagate_compact", "_registered_sources",
    }:
        from . import spatial
        return getattr(spatial, name)
    raise AttributeError(name)
