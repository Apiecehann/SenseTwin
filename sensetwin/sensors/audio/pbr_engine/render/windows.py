"""Local render windows for active drive, decay and bounded propagation."""
from __future__ import annotations

import math
import numpy as np

from ..core.constants import C_AIR, SR
from .window_bounds import bound_distance, source_bounds


def _sample_axis(length):
    axis = np.arange(length)
    axis.setflags(write=False)
    return axis
    axis = np.arange(length)
    axis.setflags(write=False)
    return axis


def interpolate_quaternions(samples, times, values):
    # Identity poses need no per-sample normalization or shortest-arc work.
    if np.all(values == (0., 0., 0., 1.)):
        result = np.zeros((len(samples), 4), dtype=float)
        result[:, 3] = 1.
        return result
    indices = np.clip(np.searchsorted(times, samples, side="right") - 1,
                      0, len(times) - 2)
    starts, ends = values[indices], values[indices + 1]
    duration = times[indices + 1] - times[indices]
    fraction = ((samples - times[indices]) / duration)[:, None]
    return slerp(starts, ends, fraction)


def slerp(starts, ends, fraction):
    dots = np.sum(starts * ends, axis=1)
    signs = np.where(dots < 0.0, -1.0, 1.0)
    ends = ends * signs[:, None]
    dots = np.clip(dots * signs, -1.0, 1.0)
    omega = np.arccos(dots)[:, None]
    sine = np.sin(omega)
    linear = np.abs(sine[:, 0]) < 1.0e-12
    safe = np.where(linear[:, None], 1.0, sine)
    result = (np.sin((1.0 - fraction) * omega) * starts
              + np.sin(fraction * omega) * ends) / safe
    if np.any(linear):
        result[linear] = ((1.0 - fraction[linear]) * starts[linear]
                          + fraction[linear] * ends[linear])
    return result / np.linalg.norm(result, axis=1)[:, None]


def active_span(drive: np.ndarray, start: int,
                n_samples: int) -> tuple[int, int]:
    """Absolute nonzero forcing span, or an empty span at the source start."""
    active = np.flatnonzero(np.any(drive != 0.0, axis=0))
    if not len(active):
        point = min(max(int(start), 0), n_samples)
        return point, point
    return (min(n_samples, start + int(active[0])),
            min(n_samples, start + int(active[-1]) + 1))


def decay_tail(bank) -> int:
    """One RT60 of the slowest mode, rounded up to whole audio samples."""
    if not len(bank.frequency_hz):
        return 0
    return int(math.ceil(float(np.max(bank.rt60_s)) * SR))


def render_span(bank, drive: np.ndarray, start: int, n_samples: int,
                margin: int = 0) -> tuple[int, int]:
    """Active drive plus decay, widened only by the propagation margin."""
    first, last = active_span(drive, start, n_samples)
    if last <= first:
        return first, first
    return max(0, first - margin), min(n_samples, last + decay_tail(bank))


def propagation_margin(listener, bank, n_samples: int) -> int:
    """Conservative Dmax/c sample margin, or the full clip if unknown."""
    if listener is None:
        return 0
    distance = _propagation_distance(listener, bank)
    if distance is None:
        return n_samples
    return min(n_samples, int(math.ceil(distance * SR / C_AIR)) + 2)


def _propagation_distance(listener, bank):
    source = source_bounds(bank)
    if source is None:
        return None
    receiver = listener.position_bounds
    if receiver is None:
        return None
    return bound_distance(source, receiver)


def geometry_span(start: int, stop: int, margin: int,
                  n_samples: int) -> tuple[int, int]:
    """Retarded pose history for an output span, bounded by Dmax/c."""
    return max(0, start - margin), stop


def impact_span(rows, bank, n_samples: int, pulse_samples: int = 0,
                seating=None) -> tuple[int, int]:
    """First impact onset through pulse and RT60 decay, or the full clip."""
    if rows is None or not len(rows):
        return 0, 0
    if seating is not None and not np.all(np.asarray(seating) == 1.0):
        return 0, n_samples
    starts = np.floor(np.asarray(rows)[:, 0] * SR).astype(int)
    first = max(0, int(np.min(starts)))
    last = min(n_samples, int(np.max(starts)))
    stop = min(n_samples, last + pulse_samples + decay_tail(bank))
    return first, stop


def constant_source(source):
    """Reuse immutable source pose flags without rescanning full tracks."""
    from ..physics.posed_track import constant_pose

    flags = getattr(source, "constant_poses", None)
    if flags is not None:
        return all(flags)
    tracks = getattr(source, "poses", source)
    return all(constant_pose(track) for track in tracks)


def receiver_sampler(listener):
    """Map source-local retarded times onto an absolute listener context."""
    if listener.start_sample == 0:
        return listener.receiver_at
    absolute = listener._parent_context or listener
    offset = listener.start_sample / SR

    def absolute_receiver_at(times):
        values = np.asarray(times, dtype=float) + offset
        return absolute.receiver_at(values)

    return absolute_receiver_at


def listener_window(listener, start: int, stop: int):
    """Materialize only the requested geometry span for one microphone."""
    if listener is None:
        return None
    return listener.replace_window(
        listener.positions[start:stop], listener.quaternions[start:stop],
        start, listener.moving)


def _window_poses(tracks, start: int, stop: int, offset: int):
    """Return read-only pose views with clamped endpoints."""
    from ..physics.posed_track import trusted_pose_tracks

    count = len(tracks[0])
    first, last = start - offset, stop - offset
    if first >= 0 and last <= count:
        return trusted_pose_tracks(
            tuple(track[first:last] for track in tracks), len(tracks))
    indices = np.clip(np.arange(start, stop) - offset, 0, count - 1)
    return trusted_pose_tracks(
        tuple(track[indices] for track in tracks), len(tracks))


def _window_source(source, poses):
    from dataclasses import replace

    from ..physics.posed_radiation import PosedRadiationSource

    if type(source) is PosedRadiationSource:
        return _copy_posed_source(source, poses)
    return replace(source, poses=poses)


def _copy_posed_source(source, poses):
    window = object.__new__(type(source))
    for name in ("base", "poses", "cache"):
        value = poses if name == "poses" else getattr(source, name)
        object.__setattr__(window, name, value)
    object.__setattr__(window, "_render_bounds",
                       getattr(source, "render_bounds", None))
    return window


def bank_window(bank, start: int, stop: int, offset: int):
    """Sample active pose tracks only over one absolute geometry window."""
    source = getattr(bank, "radiation_source", None)
    if source is None or not hasattr(source, "poses"):
        return bank
    from dataclasses import replace

    tracks = source.poses
    if not tracks:
        return bank
    poses = _window_poses(tracks, start, stop, offset)
    return replace(bank, radiation_source=_window_source(source, poses))
