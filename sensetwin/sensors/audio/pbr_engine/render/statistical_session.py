"""Adapt applied friction chunks to the incremental statistical renderer."""
from __future__ import annotations

from copy import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np


def render_statistical(session, window, audio) -> tuple[int, int]:
    renderer = _ensure_renderer(
        session, window.observation, window.pre_roll_start_sample)
    obs = window.observation
    first = window.start_sample - window.pre_roll_start_sample
    stop = window.stop_sample - window.pre_roll_start_sample
    view = SimpleNamespace(
        start_sample=first, stop_sample=stop,
        absolute_start_sample=window.pre_roll_start_sample,
        chunk_index=session.window_count)
    chunks = tuple(_local_chunk(chunk, window.pre_roll_start_sample,
                                obs.n_samples) for chunk in
                   getattr(window, "friction_chunks", ()))
    sink = np.zeros((obs.n_samples, audio.shape[0]), dtype=np.float64)
    renderer.render_window(view, chunks, sink)
    _add_core(audio, sink, first, stop)
    meta = renderer.meta
    accumulate = getattr(session.renderer, "_accumulate_cache", None)
    if accumulate is not None:
        accumulate(meta)
    accumulate = getattr(session.renderer, "_accumulate_energy", None)
    if accumulate is not None:
        accumulate(meta)
    return _activity(meta)


def _add_core(audio, sink, first, stop):
    friction = sink[first:stop].T
    if audio.shape != friction.shape:
        raise ValueError("statistical friction core shape mismatch")
    if audio.size:
        audio += friction


def _ensure_renderer(session, obs, origin_sample):
    if session.statistical is None:
        from .statistical_friction import StatisticalFrictionRenderer
        session.statistical = StatisticalFrictionRenderer(
            obs.group_objects, sample_rate=session.sample_rate)
    from .listener import build_listener_track
    track = build_listener_track(
        obs.microphones, obs.microphone_frames, obs.n_samples,
        obs.duration_s, acoustic_frame=obs.acoustic_frame)
    session.statistical.listeners = tuple(
        replace(context, start_sample=origin_sample)
        for context in track.contexts)
    return session.statistical


def _local_chunk(chunk, offset: int, count: int):
    start = max(0, int(chunk.start_sample) - offset)
    stop = min(count, int(chunk.stop_sample) - offset)
    scale = 1.0 / 48000.0
    rows = tuple(replace(row, start_s=row.start_s - offset * scale,
                         end_s=row.end_s - offset * scale)
                 for row in chunk.rows)
    return replace(chunk, start_sample=start, stop_sample=stop, rows=rows)


def _activity(meta) -> tuple[int, int]:
    rows = meta.get("energy", {}).get("pair_energy", ())
    return (sum(int(row.get("active_windows", 0)) for row in rows),
            sum(int(row.get("active_runs", 0)) for row in rows))


def without_structural_friction(session, obs):
    sources = getattr(obs, "friction_sources", ())
    if not session.statistical_friction or not sources:
        return obs
    window = copy(obs)
    window.friction_sources = ()
    window._stream_statistical_friction = True
    return window
