"""One mechanical friction pass with packed multi-microphone gain readout."""
from __future__ import annotations

from itertools import islice

import numpy as np

from . import friction_batch as batch
from .friction_gain_values import (
    execute_gain_requests, materialize_window_requests,
)
from .listener import active_listener


def render_prepared_channels(renderer, prepared, contexts):
    """Render every microphone against one staged mechanical terminal state."""
    channels = np.zeros(
        (len(contexts), prepared.n_samples), dtype=np.float64)
    if not contexts:
        return channels
    plans = ((bank.bank, bank.drive, bank.start, batch._bank_key(bank))
             for source in prepared.sources for bank in source.banks)
    staged = batch._stage_state(renderer)
    remaining = iter(plans)
    while chunk := tuple(islice(remaining, batch._NATIVE_BANKS_PER_BATCH)):
        _render_chunk(staged, chunk, contexts, channels, prepared.n_samples)
    batch._commit_state(renderer, staged)
    return channels


def _render_chunk(renderer, chunk, contexts, channels, n_samples):
    windows, requests = _channel_windows(chunk, contexts, n_samples)
    execute_gain_requests(requests)
    gains = materialize_window_requests(requests)
    cursor = 0
    descriptors = []
    for channel_windows in windows:
        count = len(channel_windows)
        local = gains[cursor:cursor + count]
        descriptors.extend(_channel_jobs(renderer, channel_windows, local))
        cursor += count
    _dispatch(renderer, descriptors)
    _accumulate(renderer, descriptors, windows, channels)


def _channel_windows(chunk, contexts, n_samples):
    windows, requests = [], []
    for context in contexts:
        token = active_listener.set(context)
        try:
            local = batch._windows(chunk, n_samples)
        finally:
            active_listener.reset(token)
        windows.append(local)
        requests.extend(window.gains for window in local)
    return windows, requests


def _channel_jobs(renderer, windows, gains):
    return [batch._forced_job(renderer, _with_gains(window, gain))
            for window, gain in zip(windows, gains)]


def _with_gains(window, gain):
    from dataclasses import replace

    return replace(window, gains=gain)


def _dispatch(renderer, descriptors):
    if not descriptors:
        return
    from .friction_prepared import FrictionRenderError

    try:
        batch._dispatch(renderer, descriptors)
    except (RuntimeError, ValueError) as error:
        raise FrictionRenderError(str(error)) from error


def _accumulate(renderer, descriptors, windows, channels):
    cursor = 0
    for index, channel_windows in enumerate(windows):
        count = len(channel_windows)
        local = descriptors[cursor:cursor + count]
        for window, job in zip(channel_windows, local):
            size = window.stop - window.start
            target = channels[index, window.start:window.stop]
            target += job._audio_output[:size]
        if index == 0:
            _store_terminal(renderer, channel_windows, local)
        cursor += count


def _store_terminal(renderer, windows, descriptors):
    state = getattr(renderer, "modal_state", {})
    for window, job in zip(windows, descriptors):
        if window.key is not None:
            batch._store_terminal(state, window.key, job)
