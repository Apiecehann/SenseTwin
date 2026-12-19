"""Ordered listener rendering and direct free-field source propagation."""
from __future__ import annotations

from contextvars import ContextVar
import copy
import math

import numpy as np

from ..core.constants import C_AIR, SR
from . import listener as listener_api
from .coordinates import is_identity_frame
from .channel_dispatch_policy import _cuda_available, parallel_automatic

_active_listener = listener_api.active_listener
_registered_sources: ContextVar[tuple] = ContextVar(
    "registered_listener_sources", default=())


def render_spatial_48k(renderer, obs):
    """Render one independently budgeted channel per declared microphone."""
    token = _active_listener.set(None)
    sources_token = _registered_sources.set(())
    try:
        return _render_spatial_48k(renderer, obs)
    finally:
        _registered_sources.reset(sources_token)
        _active_listener.reset(token)


def _render_spatial_48k(renderer, obs):
    from .channel_dispatch import render_channels
    from .listener_cache import listener_track

    frame = getattr(obs, "acoustic_frame", None)
    track = listener_track(renderer, obs, frame)
    if not track.contexts:
        pcm, meta = _render_mono(renderer, obs)
        return pcm[None, :], {
            **meta, "microphone_ids": [], "channels": [meta]}
    obs = _group_observation(obs, frame)
    source_plan = _prepare_source_plan(renderer, obs)
    try:
        reference_meta = _reference_metadata(renderer, obs, source_plan)
        parallel = _parallel_automatic(renderer, obs, track, source_plan)
        return render_channels(
            renderer, obs, track, reference_meta, source_plan, parallel,
            _active_listener, _registered_sources)
    finally:
        if source_plan is not None:
            source_plan.close()


def _render_mono(renderer, obs):
    fn = getattr(renderer, "_render_window_mono", None)
    if fn is None:
        fn = renderer.render_stream_window
    return fn(obs)


def _prepare_source_plan(renderer, obs):
    from .prepared import prepare_source_plan
    return prepare_source_plan(renderer, obs)


def _reference_metadata(renderer, obs, source_plan):
    if source_plan is not None and source_plan.object_energy:
        return source_plan.reference_metadata()
    _pcm, metadata = _reference_render(renderer, obs, source_plan)
    return metadata


def _automatic_object_energy(obs, source_plan):
    return (bool(getattr(obs, "friction_sources", ()))
            and bool(getattr(obs, "group_auto_measured", False))
            and source_plan is not None and source_plan.object_energy)


def _parallel_automatic(renderer, obs, track, source_plan):
    return parallel_automatic(
        renderer, obs, track, source_plan, _automatic_object_energy,
        _cuda_available)


def _group_observation(obs, frame):
    """Expose world event positions in group space exactly once."""
    if is_identity_frame(frame):
        return obs
    from .friction_geometry import group_friction_sources

    grouped = copy.copy(obs)
    grouped.events = _group_events(obs.events, frame)
    grouped.friction_sources = group_friction_sources(
        getattr(obs, "friction_sources", ()), frame)
    return grouped


def _group_events(events, frame):
    grouped = []
    for event in events:
        position = getattr(event, "position_m", None)
        if position is None:
            grouped.append(event)
            continue
        placed = copy.copy(event)
        placed.position_m = frame.point(position)
        grouped.append(placed)
    return type(events)(grouped)


def _reference_render(renderer, obs, source_plan=None):
    """Render the independent one-metre source-domain reference once."""
    token = _active_listener.set(None)
    sources_token = _registered_sources.set(())
    try:
        if source_plan is not None:
            return source_plan.render()
        return _render_mono(renderer, obs)
    finally:
        _registered_sources.reset(sources_token)
        _active_listener.reset(token)


def register_source_position(source_position, time_s: float | None = None):
    """Register a physical anchor for conservative budget geometry."""
    listener = _active_listener.get()
    if listener is None:
        return
    values = _registered_source_values(
        source_position, len(listener.positions))
    if time_s is not None and not math.isfinite(time_s):
        raise ValueError("source time must be finite")
    _registered_sources.set(_registered_sources.get() + ((values, time_s),))


def _registered_source_values(source_position, n: int):
    values = np.asarray(source_position, dtype=float)
    valid = values.shape == (3,) or values.shape == (n, 3)
    if not valid or not np.all(np.isfinite(values)):
        raise ValueError("source position must be a finite point or track")
    return values


def listener_distance_scale(n: int) -> np.ndarray:
    """Conservative squared-amplitude geometry factor per receive sample."""
    listener = _active_listener.get()
    sources = _registered_sources.get()
    if listener is None or not sources:
        return np.ones(n)
    anchors = iter(sources)
    scale = _source_distance_scale(next(anchors)[0], listener, n)
    for source, _ in anchors:
        np.minimum(scale, _source_distance_scale(source, listener, n),
                   out=scale)
    return scale


def listener_event_arrival(time_s: float, source_position,
                          n: int) -> int | None:
    """Receiver sample of an in-clip event, or None when it arrives late."""
    listener = _active_listener.get()
    at = int(round(time_s * SR))
    if listener is None or not 0 <= at < n:
        return at
    candidates = _event_anchors(time_s, source_position)
    if not candidates:
        return at
    return _event_arrival(candidates[0], listener, at, n)


def listener_event_distance_scale(time_s: float, source_position,
                                  n: int) -> float:
    """Geometry factor for event credit at its delayed receiver arrival."""
    listener = _active_listener.get()
    at = int(round(time_s * SR))
    if listener is None or not 0 <= at < n:
        return 1.0
    arrival = listener_event_arrival(time_s, source_position, n)
    if arrival is None:
        return 0.0
    factors = [_event_factor(source, listener, at, n, arrival)
               for source in _event_anchors(time_s, source_position)]
    return float(min(factors, default=1.0))


def _event_anchors(time_s, source_position):
    if source_position is not None:
        return (np.asarray(source_position, dtype=float),)
    tolerance = 0.25 / SR
    return tuple(source for source, at in _registered_sources.get()
                 if at is not None and abs(at - time_s) <= tolerance)


def _event_factor(source, listener, at: int, n: int, arrival: int):
    from .listener_geometry import _MIN_DISTANCE_M
    distance = _geometry_distance(source, listener, n)
    maximum = float(np.max(distance[:arrival + 1]))
    return 1.0 / max(maximum, _MIN_DISTANCE_M)**2


def _arrival_update(at, distance, arrival, n):
    index = min(round(arrival), n-1)
    return at+float(distance[index])*SR/C_AIR


def _clip_sample(arrival, n):
    rounded = round(arrival)
    return rounded if 0 <= rounded < n else None


def _event_arrival(source, listener, at: int, n: int) -> int | None:
    distance = _geometry_distance(source, listener, n)
    arrival = float(at)
    for _ in range(16):
        retarded = _arrival_update(at, distance, arrival, n)
        if abs(retarded-arrival) < 1.0e-10:
            arrival = retarded
            break
        arrival = retarded
    return _clip_sample(arrival, n)


def _geometry_distance(source, listener, n: int):
    if np.asarray(source).shape == (n, 3):
        from .listener_geometry import retarded_geometry
        return retarded_geometry(source, listener, n)[0]
    return _source_distance(source, listener, n)


def _source_distance_scale(source, listener, n: int):
    from .listener_geometry import _MIN_DISTANCE_M
    distance = _geometry_distance(source, listener, n)
    maximum = np.maximum.accumulate(distance)
    scale = 1.0 / np.maximum(maximum, _MIN_DISTANCE_M)**2
    return np.nan_to_num(scale, nan=0.0, posinf=0.0, neginf=0.0)


def _source_distance(source, listener, n: int):
    from .listener_geometry import (
        _MIN_DISTANCE_M, fixed_distance, source_track,
    )
    fixed = fixed_distance(source, listener, n)
    if fixed is not None:
        return np.broadcast_to(fixed, (n,))
    source_positions = source_track(source, n)
    return np.maximum(np.linalg.norm(
        listener.positions - source_positions, axis=1), _MIN_DISTANCE_M)


def _propagation_listener(n: int):
    listener = _active_listener.get()
    if listener is None:
        raise RuntimeError("propagate_compact requires an active listener")
    if len(listener.positions) != n:
        raise ValueError("source sample count must align with the listener")
    return listener


def _source_strength(source_strength, n: int):
    strength = _expand_strength(source_strength, n)
    if strength.shape != (n,):
        raise ValueError("source strength must be sample-aligned")
    if not np.all(np.isfinite(strength)):
        raise ValueError("source strength must be finite")
    return strength


def _expand_strength(source_strength, n: int):
    strength = np.asarray(source_strength, dtype=float)
    if strength.ndim == 0:
        return np.full(n, float(strength))
    return strength


def propagate_compact(source_strength, source_position, n: int) -> np.ndarray:
    """Evaluate 1/r amplitude and r/c delay directly from source strength."""
    listener = _propagation_listener(n)
    strength = _source_strength(source_strength, n)
    from .listener_geometry import retarded_geometry
    distance, retarded = retarded_geometry(
        source_position, listener, n)
    delayed = np.interp(retarded, np.arange(n), strength,
                        left=0.0, right=0.0)
    register_source_position(source_position)
    result = delayed / distance
    if not np.all(np.isfinite(result)):
        raise ValueError("propagated pressure must be finite")
    return result


def __getattr__(name):
    """Lazily preserve private geometry names used by friction rendering."""
    if name == "_MIN_DISTANCE_M":
        from .listener_geometry import _MIN_DISTANCE_M
        return _MIN_DISTANCE_M
    if name == "_retarded_geometry":
        from .listener_geometry import retarded_geometry
        return retarded_geometry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
