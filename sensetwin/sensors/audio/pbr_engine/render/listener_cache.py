"""Fixed-size cache of derived listener geometry tracks."""
from __future__ import annotations

from . import listener as listener_api
from ..core.cache import ByteLRU


def listener_track(renderer, obs, frame):
    key = (id(obs.microphones), id(obs.microphone_frames), obs.n_samples,
           id(frame))
    cache = _cache(renderer)
    track = cache.get(key)
    if track is None:
        track = listener_api.build_listener_track(
            obs.microphones, obs.microphone_frames, obs.n_samples,
            obs.duration_s, acoustic_frame=frame)
        cache.put(key, track)
    return track


def _cache(renderer):
    cache = getattr(renderer, "_derived_cache", None)
    if not isinstance(cache, ByteLRU):
        cache = renderer._derived_cache = ByteLRU(max_entries=8)
    return cache
