"""Native friction jobs in bank order on the caller thread."""
from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, replace
from contextvars import ContextVar
from itertools import islice

import numpy as np

from ..core.constants import SR
from .friction_gains import (
    local_gains, materialize_window_gains, prepare_window_gains,
)
from .friction_prepared import FrictionRenderError
from .friction_owners import JointPlan, _bank_key, bank_plans
from .listener import active_listener
from .native_batch import PbrJobKind, make_job
from .rigid.pulse import _native_modes, _native_quad
from .rigid.receiver import forced_latency


_NATIVE_BANKS_PER_BATCH = 8
render_span = ContextVar("friction_render_span", default=None)


@dataclass(frozen=True)
class _ForcedWindow:
    bank: object
    drive: np.ndarray
    offset: int
    start: int
    stop: int
    gains: tuple
    key: tuple | None


def render_prepared(renderer, prepared, audio, *, device=False) -> None:
    """Resolve shared motion before splitting native batches."""
    plans = bank_plans(prepared)
    render_banks(renderer, plans, audio, prepared.n_samples, device=device)


def render_banks(renderer, plans, audio, n_samples, *, device=False):
    if _device_listener(device):
        plans = tuple(plans)
        if _try_device(renderer, plans, audio, n_samples):
            return
    _render_native(renderer, plans, audio, n_samples)


def _device_listener(device):
    return device and active_listener.get() is not None


def _try_device(renderer, plans, audio, n_samples):
    from .forced_device import DeviceUnsupported, render_banks_device

    if _requires_native(renderer, plans):
        _device_fallback(renderer)
        return False
    try:
        render_banks_device(plans, audio, n_samples)
    except DeviceUnsupported:
        _device_fallback(renderer)
        return False
    return True


def _requires_native(renderer, plans):
    if getattr(renderer, "modal_state", None) is not None:
        return True
    return bool(forced_latency(plan[0] for plan in plans))


def _device_fallback(renderer):
    if renderer is not None:
        renderer._stream_fallback_count += 1


def _render_native(renderer, plans, audio, n_samples):
    """Render bounded native chunks and commit once in bank order."""
    staged = _stage_state(renderer)
    staging = audio.copy()
    remaining = iter(plans)
    while chunk := tuple(islice(remaining, _NATIVE_BANKS_PER_BATCH)):
        windows = _windows(chunk, n_samples, staged)
        windows = replace_gains(windows, materialize_window_gains(
            tuple(window.gains for window in windows)))
        _accumulate(staged, windows, staging)
        del windows
    audio[...] = staging
    _commit_state(renderer, staged)


def _stage_state(renderer):
    if not hasattr(renderer, "modal_state"):
        return renderer
    staged = copy(renderer)
    staged.modal_state = deepcopy(renderer.modal_state)
    return staged


def _commit_state(renderer, staged):
    if hasattr(renderer, "modal_state"):
        renderer.modal_state = staged.modal_state


def _accumulate(renderer, windows, staging):
    descriptors = [_forced_job(renderer, item) for item in windows]
    _run(renderer, descriptors)
    for item, job in zip(windows, descriptors):
        count = item.stop - item.start
        staging[item.start:item.stop] += job._audio_output[:count]


def _windows(plans, n_samples, renderer=None):
    windows = (_window(plan, n_samples, renderer) for plan in plans
               if len(plan[0].frequency_hz))
    return [item for item in windows if item is not None]


def _window(plan, n_samples, renderer):
    from .friction import _bank_window

    bank, drive, offset, key = _plan_parts(plan)
    window = _bank_window(bank, drive, offset, n_samples)
    span = render_span.get()
    if isinstance(plan, JointPlan) or _full_interval(renderer, key, span):
        window = _interval(bank, window, n_samples)
    bounds = _window_bounds(window, span, n_samples)
    if bounds is None:
        return None
    start, stop, margin = bounds
    gains = _window_gains(bank, start, stop, offset, margin)
    return _ForcedWindow(bank, drive, offset, start, stop, gains, key)


def _full_interval(renderer, key, span):
    if not _friction_key(key):
        return False
    return span is not None or key in getattr(renderer, "modal_state", {})


def _interval(bank, window, count):
    from .friction_windows import _propagation_margin

    if window is not None:
        return 0, count, window[2]
    return 0, count, _propagation_margin(bank, active_listener.get(), count)


def replace_gains(windows, gains):
    return [replace(window, gains=gain)
            for window, gain in zip(windows, gains)]


def _window_gains(bank, start, stop, offset, margin):
    if hasattr(active_listener.get(), "positions"):
        return prepare_window_gains(bank, start, stop, offset, margin)
    return local_gains(bank, start, stop, offset, margin)


def _plan_parts(plan):
    return plan[0], plan[1], plan[2], plan[3] if len(plan) > 3 else None


def _window_bounds(window, span, n_samples):
    from .friction_windows import clip_window_span
    window = _fallback_window(window, span)
    if window is None:
        return None
    start, stop, margin = window
    start, stop = clip_window_span(start, stop, span, n_samples)
    return (start, stop, margin) if stop > start else None


def _fallback_window(window, span):
    if window is None and span is not None:
        return span[0], span[1], 0
    return window


def _forced_job(renderer, window):
    from .friction import _local_drive

    modes = _native_modes(window.bank)
    real, imag, stride = window.gains
    drive = _local_drive(
        window.drive, window.offset, window.start, window.stop)
    count = window.stop - window.start
    out = np.zeros(count)
    state = getattr(renderer, "modal_state", {})
    initial_q, initial_v = state.get(window.key, (None, None))
    if initial_q is not None and len(initial_q) != len(modes):
        raise FrictionRenderError("modal state mode count changed")
    final_q, final_v = np.zeros(len(modes)), np.zeros(len(modes))
    job = make_job(
        PbrJobKind.FORCED_AUDIO, sample_rate=SR,
        modes=modes, n_modes=len(modes), quad=_native_quad(window.bank),
        listener_real=real, listener_imag=imag, listener_stride=stride,
        initial_q=initial_q, initial_v=initial_v,
        forcing_tracks=drive, out_audio=out, n_samples=count,
        final_q=final_q, final_v=final_v)
    job._audio_output = out
    job._final_q, job._final_v = final_q, final_v
    job._window = window
    return job


def render_bank(renderer, bank, drive, audio, offset, n_samples, span=None):
    """Render one diagnostic bank in one native forced-audio batch."""
    from .friction import _bank_window

    window = _bank_window(bank, drive, offset, n_samples, span)
    if window is None:
        return
    start, stop, margin = window
    gains = local_gains(bank, start, stop, offset, margin)
    item = _ForcedWindow(bank, drive, offset, start, stop, gains, None)
    staging = audio.copy()
    _accumulate(renderer, (item,), staging)
    audio[...] = staging


def _run(renderer, descriptors):
    _dispatch(renderer, descriptors)
    for job in descriptors:
        window = getattr(job, "_window", None)
        if window is not None and window.key is not None:
            state = getattr(renderer, "modal_state", {})
            _store_terminal(state, window.key, job)


def _store_terminal(state, key, job):
    for previous in tuple(state):
        if _superseded_key(previous, key):
            del state[previous]
    state[key] = (job._final_q.copy(), job._final_v.copy())


def _superseded_key(previous, key):
    return _friction_key(previous) and previous[:-1] == key[:-1]


def _friction_key(key):
    return isinstance(key, tuple) and len(key) == 4


def _dispatch(renderer, descriptors):
    if not descriptors:
        return
    _dispatch_batch(renderer, descriptors)


def _dispatch_batch(renderer, descriptors):
    batch = getattr(renderer, "native_batch", None)
    if batch is None:
        raise FrictionRenderError(
            "Friction rendering requires the native batch dispatcher")
    try:
        batch.run(descriptors)
    except (RuntimeError, ValueError) as error:
        raise FrictionRenderError(str(error)) from error
