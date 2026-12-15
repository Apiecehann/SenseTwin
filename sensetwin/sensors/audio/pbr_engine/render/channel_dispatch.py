"""Bounded, ordered dispatch of independently prepared listener channels."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context

import numpy as np

_MAX_CHANNELS = 2


def render_channels(renderer, obs, track, reference_meta, source_plan,
                    parallel, listener_var, sources_var):
    """Render declared channels serially or with isolated prepared plans."""
    if parallel:
        results = _render_parallel(
            renderer, obs, track.contexts, source_plan, listener_var,
            sources_var)
    else:
        results = _render_serial(renderer, obs, track.contexts, source_plan,
                                 listener_var, sources_var)
    return _assemble(obs, track, reference_meta, results)


def _render_serial(renderer, obs, contexts, source_plan, listener_var,
                   sources_var):
    results = []
    for context in contexts:
        results.append(_render_serial_channel(
            renderer, obs, context, source_plan, listener_var, sources_var))
    return results


def _render_serial_channel(renderer, obs, context, source_plan, listener_var,
                            sources_var):
    plan = _channel_plan(renderer, obs, source_plan)
    token = listener_var.set(context)
    sources_token = sources_var.set(())
    try:
        pcm, meta = _render_with_plan(renderer, obs, plan)
        if source_plan is None or not source_plan.object_energy:
            pcm, budget = renderer._finalize_listener_pcm(pcm, obs)
            meta = {**meta, **budget}
        return pcm, meta, None
    finally:
        sources_var.reset(sources_token)
        listener_var.reset(token)
        _close_channel(plan, source_plan)


def _render_parallel(renderer, obs, contexts, source_plan, listener_var,
                      sources_var):
    results = [None] * len(contexts)
    futures = {}
    workers = min(_MAX_CHANNELS, len(contexts))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        try:
            futures = _submit_channels(
                executor, renderer, obs, contexts, source_plan, listener_var,
                sources_var)
            _collect_channels(futures, results)
        except BaseException:
            _cancel_channels(futures)
            raise
    return results


def _submit_channels(executor, renderer, obs, contexts, source_plan,
                      listener_var, sources_var):
    futures = {}
    for index, context in enumerate(contexts):
        future = executor.submit(
            copy_context().run, _render_parallel_channel, renderer, obs,
            context, source_plan, listener_var, sources_var)
        futures[future] = index
    return futures


def _collect_channels(futures, results):
    for future in as_completed(futures):
        results[futures[future]] = future.result()


def _cancel_channels(futures):
    for future in futures:
        future.cancel()


def _render_parallel_channel(renderer, obs, context, source_plan,
                              listener_var, sources_var):
    plan = _channel_plan(renderer, obs, source_plan)
    try:
        reference_meta = plan.reference_metadata()
        token = listener_var.set(context)
        sources_token = sources_var.set(())
        try:
            pcm, meta = plan.render()
            return pcm, meta, reference_meta
        finally:
            sources_var.reset(sources_token)
            listener_var.reset(token)
    finally:
        _close_channel(plan, source_plan)


def _channel_plan(renderer, obs, source_plan):
    prepared = getattr(source_plan, "prepared", None)
    clone = getattr(prepared, "clone_for_channel", None)
    if clone is None:
        return source_plan
    from .prepared import SourceRenderPlan
    return SourceRenderPlan(renderer, obs, clone())


def _close_channel(plan, source_plan):
    if plan is not source_plan:
        plan.close()


def _render_with_plan(renderer, obs, source_plan):
    if source_plan is not None:
        return source_plan.render()
    fn = getattr(renderer, "_render_window_mono", None)
    if fn is None:
        fn = renderer.render_stream_window
    return fn(obs)


def _assemble(obs, track, reference_meta, results):
    channels = np.empty((len(results), obs.n_samples), dtype=np.float32)
    metadata = []
    for index, (pcm, meta, _reference) in enumerate(results):
        channels[index] = np.asarray(pcm, dtype=np.float32)
        metadata.append(meta)
    return channels, _spatial_metadata(track, reference_meta, metadata)


def _spatial_metadata(track, reference_meta, metadata) -> dict:
    result = dict(reference_meta)
    result.update({
        "microphone_ids": [context.spec.id for context in track.contexts],
        "moving": track.moving,
        "channels": metadata,
    })
    return result
