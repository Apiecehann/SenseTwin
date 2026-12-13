"""Native friction jobs in compiled source/bank order on the caller thread."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice

import numpy as np

from ..core.constants import SR
from .friction_gains import local_gains
from .friction_prepared import FrictionRenderError
from .listener import active_listener
from .native_batch import PbrJobKind, make_job
from .rigid.pulse import _native_modes, _native_quad


_NATIVE_BANKS_PER_BATCH = 8


@dataclass(frozen=True)
class _ForcedWindow:
    bank: object
    drive: np.ndarray
    offset: int
    start: int
    stop: int
    gains: tuple


def render_prepared(renderer, prepared, audio, *, device=False) -> None:
    """Render bounded native chunks, then commit in source/bank order."""
    plans = ((bank.bank, bank.drive, bank.start)
             for source in prepared.sources for bank in source.banks)
    render_banks(renderer, plans, audio, prepared.n_samples, device=device)


def render_banks(renderer, plans, audio, n_samples, *, device=False):
    if _device_listener(device):
        plans = tuple(plans)
        if _try_device(plans, audio, n_samples):
            return
    _render_native(renderer, plans, audio, n_samples)


def _device_listener(device):
    return device and active_listener.get() is not None


def _try_device(plans, audio, n_samples):
    from .forced_device import DeviceUnsupported, render_banks_device

    try:
        render_banks_device(plans, audio, n_samples)
    except DeviceUnsupported:
        return False
    return True


def _render_native(renderer, plans, audio, n_samples):
    """Render bounded native chunks and commit once in source/bank order."""
    staging = audio.copy()
    remaining = iter(plans)
    while chunk := tuple(islice(remaining, _NATIVE_BANKS_PER_BATCH)):
        windows = _windows(chunk, n_samples)
        _accumulate(renderer, windows, staging)
        del windows
    audio[...] = staging


def _accumulate(renderer, windows, staging):
    descriptors = [_forced_job(item) for item in windows]
    _run(renderer, descriptors)
    for item, job in zip(windows, descriptors):
        count = item.stop - item.start
        staging[item.start:item.stop] += job._audio_output[:count]


def _windows(plans, n_samples):
    from .friction import _bank_window

    windows = []
    for bank, drive, offset in plans:
        window = _bank_window(bank, drive, offset, n_samples)
        if window is None:
            continue
        start, stop, margin = window
        gains = local_gains(bank, start, stop, offset, margin)
        windows.append(_ForcedWindow(
            bank, drive, offset, start, stop, gains))
    return windows


def _forced_job(window):
    from .friction import _local_drive

    modes = _native_modes(window.bank)
    real, imag, stride = window.gains
    drive = _local_drive(
        window.drive, window.offset, window.start, window.stop)
    count = window.stop - window.start
    out = np.zeros(count)
    job = make_job(
        PbrJobKind.FORCED_AUDIO, sample_rate=SR,
        modes=modes, n_modes=len(modes), quad=_native_quad(window.bank),
        listener_real=real, listener_imag=imag, listener_stride=stride,
        forcing_tracks=drive, out_audio=out, n_samples=count)
    job._audio_output = out
    return job


def render_bank(renderer, bank, drive, audio, offset, n_samples, span=None):
    """Render one diagnostic bank in one native forced-audio batch."""
    from .friction import _bank_window

    window = _bank_window(bank, drive, offset, n_samples, span)
    if window is None:
        return
    start, stop, margin = window
    gains = local_gains(bank, start, stop, offset, margin)
    item = _ForcedWindow(bank, drive, offset, start, stop, gains)
    staging = audio.copy()
    _accumulate(renderer, (item,), staging)
    audio[...] = staging


def _run(renderer, descriptors):
    if not descriptors:
        return
    _dispatch(renderer, descriptors)


def _dispatch(renderer, descriptors):
    batch = getattr(renderer, "native_batch", None)
    if batch is None:
        raise FrictionRenderError(
            "Friction rendering requires the native batch dispatcher")
    try:
        batch.run(descriptors)
    except (RuntimeError, ValueError) as error:
        raise FrictionRenderError(str(error)) from error
