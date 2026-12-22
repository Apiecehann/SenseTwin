"""Modal kernels, band filters and driven mode sets."""
from __future__ import annotations

import numpy as np
from ...core.filters import butter
from ...core.numeric import numeric
from ...core.filters import filter_duration as _filter_duration

from ..listener import (
    current_listener,
    listener_gain_track,
    propagate_compact,
    register_source_position,
)


_SOURCE_BODIES = (
    "specimen", "deforming_surface", "grain_contacts", "source",
    "liquid", "basin", "cup", "vessel", "support", "receiver",
)


def _anchor_candidates(obs, names, event):
    """Declared event and scene anchors in explicit priority order."""
    candidates = []
    if event is not None:
        candidates.append(("event.position_m", event.position_m))
    for name in (*names, *_SOURCE_BODIES):
        body = obs.scene_bodies.get(name, {})
        candidates.append((f"scene_bodies[{name!r}].center_m",
                           body.get("center_m")))
    return candidates


def _anchor_point(label, value):
    """Validate one declared anchor without inventing a fallback position."""
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError(
            f"Invalid listener source anchor {label}: {value!r}")
    register_source_position(point)
    return point


def _first_anchor(obs, names, event):
    """Return the first valid declared anchor or fail explicitly."""
    for label, value in _anchor_candidates(obs, names, event):
        if value is not None:
            return _anchor_point(label, value)
    raise ValueError(
        "Spatial listener rendering requires scene_bodies center_m or "
        "event.position_m for the mechanism source anchor")


def listener_anchor(obs, *names, event=None):
    """Resolve a declared physical anchor only for spatial listener renders."""
    if current_listener() is None:
        return None
    return _first_anchor(obs, names, event)


def project_source(strength, obs, *names, event=None):
    """Project an unresolved source-strength track directly to the listener."""
    if current_listener() is None:
        return strength
    return propagate_compact(
        np.asarray(strength, dtype=np.float64),
        listener_anchor(obs, *names, event=event),
        len(strength),
    )


def signed_pressure(tracks):
    """Superpose simultaneous pressure without changing phase or gain."""
    fields = tuple(tracks)
    if not fields:
        return np.empty(0)
    shape = np.shape(fields[0])
    values = np.stack(fields)
    if not values.size:
        return np.empty(shape)
    return numeric(986, (), values, values[0].size).reshape(shape)


def _track(operation, params, inputs, size):
    if not size:
        return np.empty(0)
    return numeric(operation, params, inputs, size)


def band_filter(signal, band, sr, order=3):
    """Calibrate the drive against white noise before filtering."""
    lo, hi = map(float, band)
    if not 0. < lo < hi < .5 * sr:
        raise ValueError(f"Invalid bandpass edges {band!r} for rate {sr}")
    sos = butter(order, (lo, hi), btype="bandpass", fs=sr, output="sos")
    params = np.concatenate((_filter_duration(sos, sr, lo), sos.ravel()))
    return _track(987, params, signal, len(signal))


def finite_sum(exponent, samples):
    """Sum a geometric train from sample zero through samples - 1."""
    packed = np.asarray(exponent, dtype=complex).ravel().view(float)
    if not packed.size:
        return np.asarray(exponent).copy()
    raw = numeric(985, (samples,), packed, packed.size)
    values = raw.view(complex).reshape(np.shape(exponent))
    return values[()] if np.iscomplexobj(exponent) else values.real[()]


def modal_kernel(freq, rt, weights, sr):
    """Partition a unit drive before coherent modal superposition."""
    fields = np.column_stack(tuple(map(np.ravel, (freq, rt, weights))))
    size = int(numeric(983, (sr,), fields, 1)[0])
    return numeric(984, (sr,), fields, size)


def _params(bank, sr, spatial, pickup):
    rows = np.column_stack((
        bank.frequency_hz, bank.rt60_s, bank.mass_kg,
        bank.radiation_magnitude, pickup))
    return np.concatenate(((sr, spatial), rows.ravel()))


def modal_overlap_factor(bank):
    """Normalize the summed variance of junction-driven damped modes."""
    params = _params(bank, 0, False, bank.frequency_hz)
    return float(numeric(982, params, (), 1)[0])


def _channels(op, bank, sr, pickup, drive, n):
    params = _params(bank, sr, True, pickup)
    count = len(bank.frequency_hz)
    if not count*n:
        return np.empty((count, n))
    return numeric(op, params, drive, count*n).reshape(count, n)


def _driven_channels(source, bank, sr):
    pickup = bank.per_event_pickup_gains[0]
    return _channels(980, bank, sr, pickup, source, len(source))


def _traction_channels(bank, force, renewal, cutoff, sr):
    drive = np.stack(np.broadcast_arrays(force, renewal, cutoff))
    return _channels(981, bank, sr, bank.frequency_hz, drive, len(force))


def _read_modal(bank, channels, n):
    gains = listener_gain_track(bank, n)
    if not n:
        return np.empty(0, dtype=complex)
    if gains.ndim == 1:
        gains = np.broadcast_to(gains[:, None], channels.shape)
    track = np.asarray(gains, dtype=complex).ravel().view(float)
    return numeric(990, track, channels, 2*n).view(complex)


def traction_modes(bank, force, renewal, cutoff, sr):
    """Velocity of damped modes under a common contact force."""
    if current_listener() is not None:
        channels = _traction_channels(bank, force, renewal, cutoff, sr)
        return _read_modal(bank, channels, len(force))
    params = _params(bank, sr, False, bank.frequency_hz)
    drive = np.stack(np.broadcast_arrays(force, renewal, cutoff))
    return _track(981, params, drive, len(force))


def driven_modes(source, bank, sr):
    """Pressure from signed square-root joule increments in a modal bank."""
    if current_listener() is not None:
        channels = _driven_channels(source, bank, sr)
        return _read_modal(bank, channels, len(source))
    params = _params(bank, sr, False, bank.per_event_pickup_gains[0])
    return _track(980, params, source, len(source))
