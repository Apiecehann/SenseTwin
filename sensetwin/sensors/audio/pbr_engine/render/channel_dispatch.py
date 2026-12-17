"""Bounded, ordered dispatch of independently prepared listener channels."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from copy import copy, deepcopy

import numpy as np

_MAX_CHANNELS = 2


def render_channels(renderer, obs, track, reference_meta, source_plan,
                    parallel, listener_var, sources_var):
    """Render declared channels serially or with isolated prepared plans."""
    packed = _render_packed(renderer, source_plan, track, parallel)
    if packed is not None:
        return _assemble(obs, track, reference_meta, packed)
    if parallel:
        results = _render_parallel(
            renderer, obs, track.contexts, source_plan, listener_var,
            sources_var)
    else:
        results = _render_serial(renderer, obs, track.contexts, source_plan,
                                 listener_var, sources_var)
    return _assemble(obs, track, reference_meta, results)


def _render_packed(renderer, source_plan, track, parallel):
    if not parallel or source_plan is None:
        return None
    render = getattr(source_plan, "render_channels", None)
    if render is None:
        return None
    results = render(track.contexts)
    return None if results is None else [
        (pcm, meta, None, None) for pcm, meta in results]


def _render_serial(renderer, obs, contexts, source_plan, listener_var,
                   sources_var):
    results = []
    for context in contexts:
        results.append(_render_serial_channel(
            renderer, obs, context, source_plan, listener_var, sources_var))
    _commit_channel_state(renderer, results)
    return results


def _render_serial_channel(renderer, obs, context, source_plan, listener_var,
                            sources_var):
    plan = _channel_plan(renderer, obs, source_plan)
    renderer = _isolated_renderer(renderer)
    if hasattr(plan, "renderer"):
        plan.renderer = renderer
    token = listener_var.set(context)
    sources_token = sources_var.set(())
    try:
        pcm, meta = _render_with_plan(renderer, obs, plan)
        if source_plan is None or not source_plan.object_energy:
            pcm, budget = renderer._finalize_listener_pcm(pcm, obs)
            meta = {**meta, **budget}
        state = deepcopy(getattr(renderer, "modal_state", {}))
        return pcm, meta, None, state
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
            _commit_channel_state(renderer, results)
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


def _commit_channel_state(renderer, results):
    states = [result[3] for result in results if result is not None]
    if not states:
        return
    terminal = states[0]
    if any(not _same_modal_state(state, terminal) for state in states[1:]):
        raise RuntimeError("parallel channels produced different modal states")
    previous = getattr(renderer, "modal_state", {})
    groups = {key[0] for key in terminal if _mechanical_state_key(key)}
    merged = {key: value for key, value in previous.items()
              if not _superseded_state_key(key, groups)}
    merged.update(terminal)
    renderer.modal_state = merged


def _same_modal_state(left, right):
    if left.keys() != right.keys():
        return False
    return all(np.array_equal(left[key], right[key]) for key in left)


def _mechanical_state_key(key):
    return isinstance(key, tuple) and len(key) == 3


def _superseded_state_key(key, groups):
    return _mechanical_state_key(key) and key[0] in groups


def _render_parallel_channel(renderer, obs, context, source_plan,
                              listener_var, sources_var):
    plan = _channel_plan(renderer, obs, source_plan)
    renderer = _isolated_renderer(renderer)
    plan.renderer = renderer
    try:
        reference_meta = plan.reference_metadata()
        token = listener_var.set(context)
        sources_token = sources_var.set(())
        try:
            pcm, meta = plan.render()
            state = deepcopy(getattr(renderer, "modal_state", {}))
            return pcm, meta, reference_meta, state
        finally:
            sources_var.reset(sources_token)
            listener_var.reset(token)
    finally:
        _close_channel(plan, source_plan)


def _isolated_renderer(renderer):
    isolated = copy(renderer)
    isolated.modal_state = deepcopy(getattr(renderer, "modal_state", {}))
    return isolated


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
    for index, result in enumerate(results):
        pcm, meta = result[:2]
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
