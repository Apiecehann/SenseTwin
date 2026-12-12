"""Path-specific generic PBR descriptors for rigid impact rendering."""
from __future__ import annotations

import numpy as np

from ...core.constants import SR
from ..native_batch import PbrJobKind, make_job


def batch(renderer):
    native = getattr(renderer, "native_batch", None)
    if native is None:
        raise RuntimeError(
            "Rigid rendering requires the native batch dispatcher")
    return native


def prepare_job(rows, pulses, derivatives, stride, n):
    return make_job(
        PbrJobKind.PREPARE_IMPACT_PULSES, sample_rate=SR,
        events=rows, n_events=len(rows), out_pulses=pulses,
        out_derivatives=derivatives, pulse_stride=stride, n_samples=n)


def impact_job(plan, rows, seating, audio, force, df, pulses, derivatives,
               stride, n):
    from .pulse import (
        _native_bank_arrays, _native_quad, _seating_array,
    )

    a, b = plan.body_a, plan.body_b
    held = plan.punch_mass_kg > 0.0
    modes_a, modes_b, pickup_a, pickup_b = _native_bank_arrays(
        a, b, rows, held)
    readout = _listener_readout(a, b, n)
    return make_job(
        PbrJobKind.IMPACT, sample_rate=SR,
        modes_a=modes_a, n_modes_a=len(modes_a), quad_a=_native_quad(a),
        pickup_a=pickup_a, modes_b=modes_b, n_modes_b=len(modes_b),
        quad_b=_native_quad(b), pickup_b=pickup_b,
        listener_real_a=readout[0], listener_imag_a=readout[1],
        listener_real_b=readout[2], listener_imag_b=readout[3],
        listener_stride=readout[4], listener_readout=readout[5],
        events=rows, n_events=len(rows), seating_decay=_seating_array(
            seating, n), out_audio=audio, out_force=force,
        out_dforce_dt=df, out_event_force=pulses,
        out_event_dforce_dt=derivatives, pulse_stride=stride, n_samples=n)


def _listener_readout(a, b, n):
    from ..listener import active_listener
    from .pulse import _native_listener_gains

    if active_listener.get() is None:
        return None, None, None, None, 0, 0
    real_a, imag_a, stride_a = _native_listener_gains(a, n)
    real_b, imag_b, stride_b = _native_listener_gains(b, n)
    stride = max(stride_a, stride_b)
    return real_a, imag_a, real_b, imag_b, stride, 1


def pulse_bank_job(bank, real, imag, stride, rows, seating, pulses, out, n):
    from .pulse import _native_modes, _native_quad

    modes = _native_modes(bank)
    pickup = np.ascontiguousarray(
        bank.per_event_pickup_gains, dtype=np.float64)
    job = make_job(
        PbrJobKind.PULSE_BANK, sample_rate=SR,
        modes=modes, n_modes=len(modes), quad=_native_quad(bank),
        listener_real=real, listener_imag=imag, listener_stride=stride,
        pickup=pickup, events=rows, n_events=len(rows),
        seating_decay=seating, pulses=pulses, pulse_stride=pulses.shape[1],
        out_audio=out, n_samples=n)
    job._audio_output = out
    return job


def run(renderer, jobs, message):
    try:
        batch(renderer).run(jobs)
    except (RuntimeError, ValueError) as error:
        raise RuntimeError(f"{message}: {error}") from error
