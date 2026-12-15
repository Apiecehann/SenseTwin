"""Test-only executor for generic PBR descriptors using the Python oracle."""
from __future__ import annotations

import ctypes as C

import numpy as np

from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi


def _array(pointer, shape):
    if not pointer:
        return None
    dtype = np.int32 if isinstance(pointer, abi.Int32Ptr) else np.float64
    return np.ctypeslib.as_array(pointer, shape=shape).copy()


def _shape(pointer, count, width=None):
    if not pointer:
        return None
    return (count,) if width is None else (count, width)


def _modes(data, suffix="", count_name="n_modes"):
    count = getattr(data, count_name)
    return (_array(getattr(data, "modes" + suffix), (count, 4)),
            _array(getattr(data, "quad" + suffix), (count,)))


def _prepare(symbol, job):
    data = job.data.prepare_pulses
    events = _array(data.events, (data.n_events, 6))
    pulses = _array(data.out_pulses, _shape(
        data.out_pulses, data.n_events, data.pulse_stride))
    derivatives = _array(data.out_derivatives, _shape(
        data.out_derivatives, data.n_events, data.pulse_stride))
    rc = symbol._reference_prepare_impact_pulses(
        events, data.n_events, job.sample_rate, pulses, derivatives,
        data.pulse_stride, data.n_samples)
    _write(data.out_pulses, pulses)
    _write(data.out_derivatives, derivatives)
    return rc


def _impact(symbol, job):
    data = job.data.impact
    modes_a, quad_a = _modes(data, "_a", "n_modes_a")
    modes_b, quad_b = _modes(data, "_b", "n_modes_b")
    kwargs = dict(
        modes_a=modes_a, n_modes_a=data.n_modes_a, quad_a=quad_a,
        pickup_a=_array(data.pickup_a, _shape(
            data.pickup_a, data.n_events, data.n_modes_a)),
        modes_b=modes_b, n_modes_b=data.n_modes_b, quad_b=quad_b,
        pickup_b=_array(data.pickup_b, _shape(
            data.pickup_b, data.n_events, data.n_modes_b)),
        events=_array(data.events, (data.n_events, 6)),
        seating=_array(data.seating_decay, (data.n_samples,)),
        audio=_array(data.out_audio, (data.n_samples,)),
        force=_array(data.out_force, (data.n_samples,)),
        df=_array(data.out_dforce_dt, (data.n_samples,)),
        pulses=_array(data.out_event_force, _shape(
            data.out_event_force, data.n_events, data.pulse_stride)),
        derivatives=_array(data.out_event_dforce_dt, _shape(
            data.out_event_dforce_dt, data.n_events, data.pulse_stride)),
        stride=data.pulse_stride)
    if not data.listener_readout:
        rc = symbol._reference_impacts_quad(
            kwargs["modes_a"], data.n_modes_a, data.quad_a, kwargs["pickup_a"],
            kwargs["modes_b"], data.n_modes_b, data.quad_b, kwargs["pickup_b"],
            kwargs["events"], data.n_events, kwargs["seating"],
            job.sample_rate, kwargs["audio"], kwargs["force"], kwargs["df"],
            kwargs["pulses"], kwargs["derivatives"], data.pulse_stride,
            data.n_samples)
    else:
        rc = _listener_impact(symbol, job, kwargs)
    _write(data.out_audio, kwargs["audio"])
    _write(data.out_force, kwargs["force"])
    _write(data.out_dforce_dt, kwargs["df"])
    _write(data.out_event_force, kwargs["pulses"])
    _write(data.out_event_dforce_dt, kwargs["derivatives"])
    return rc


def _listener_impact(symbol, job, kwargs):
    data = job.data.impact
    return symbol._reference_impacts_quad_listener(
        kwargs["modes_a"], data.n_modes_a, data.quad_a,
        data.listener_real_a, data.listener_imag_a, data.listener_stride,
        kwargs["pickup_a"], kwargs["modes_b"], data.n_modes_b, data.quad_b,
        data.listener_real_b, data.listener_imag_b,
        kwargs["pickup_b"], kwargs["events"], data.n_events, kwargs["seating"],
        job.sample_rate, kwargs["audio"], kwargs["force"], kwargs["df"],
        kwargs["pulses"], kwargs["derivatives"], data.pulse_stride,
        data.n_samples)


def _bank(symbol, job, continuous=False, forced=False):
    name = "continuous_bank" if continuous else "pulse_bank"
    if forced:
        name = "forced_audio"
    data = getattr(job.data, name)
    modes, quad = _modes(data)
    audio = _array(data.out_audio, (data.n_samples,))
    args = (modes, data.n_modes, quad, data.listener_real,
            data.listener_imag, data.listener_stride)
    if continuous:
        drive = _array(data.drive_tracks, (data.n_modes, data.n_samples))
        rc = symbol._reference_bank_from_tracks(
            *args, drive, job.sample_rate, audio, data.n_samples)
    elif forced:
        drive = _array(data.forcing_tracks, (data.n_modes, data.n_samples))
        rc = symbol._reference_bank_from_forcing(
            *args, None, None, drive, job.sample_rate, audio, data.n_samples)
        _write(data.final_q, np.zeros(data.n_modes))
        _write(data.final_v, np.zeros(data.n_modes))
    else:
        events = _array(data.events, (data.n_events, 6))
        pulses = _array(data.pulses, (data.n_events, data.pulse_stride))
        seating = _array(data.seating_decay, (data.n_samples,))
        pickup = _array(data.pickup, (data.n_events, data.n_modes))
        rc = symbol._reference_bank_from_pulses(
            *args, pickup, events, data.n_events, seating,
            job.sample_rate, audio, pulses, data.pulse_stride, data.n_samples)
    _write(data.out_audio, audio)
    return rc


def _write(pointer, values):
    if pointer is not None and values is not None:
        np.ctypeslib.as_array(pointer, shape=values.shape)[:] = values


def _energy_values(job):
    from test_native_forced import _reference

    data = job.data.forced_energy
    modes, quad = _modes(data)
    count = data.n_modes
    zeros = np.zeros(count)
    _, outputs = _reference(
        modes, quad,
        _array(data.initial_q, (count,)), _array(data.initial_v, (count,)),
        _array(data.radiation_resistance, (count,)),
        _array(data.forcing_tracks, (count, data.n_samples)), job.sample_rate)
    return outputs


def _modal_values(job):
    from test_native_modal_energy import _direct_reference

    data = job.data.modal_energy
    modes, quad = _modes(data)
    return _direct_reference(
        modes, quad, _array(data.radiation_resistance, (data.n_modes,)),
        _array(data.drive_tracks, (data.n_modes, data.n_samples)),
        job.sample_rate)


def _energy(symbol, job, modal=False):
    from test_native_modal_energy import KEYS

    outputs = _modal_values(job) if modal else _energy_values(job)
    data = job.data.modal_energy if modal else job.data.forced_energy
    names = ("out_energy", "out_input_work", "out_radiated_energy",
             "out_nonradiative_loss", "out_balance_residual")
    for key, name in zip(KEYS, names):
        _write(getattr(data, name), outputs[key])
    return 0


def _summary(symbol, job, checkpoints=False):
    from test_native_forced_summary import _expected_summary

    data_name = "forced_checkpoints" if checkpoints else "forced_summary"
    data = getattr(job.data, data_name)
    source = abi.PbrJob()
    source.kind = int(abi.PbrJobKind.FORCED_ENERGY)
    source.sample_rate = job.sample_rate
    source.data.forced_energy.modes = data.modes
    source.data.forced_energy.n_modes = data.n_modes
    source.data.forced_energy.quad = data.quad
    source.data.forced_energy.initial_q = data.initial_q
    source.data.forced_energy.initial_v = data.initial_v
    source.data.forced_energy.radiation_resistance = data.radiation_resistance
    source.data.forced_energy.forcing_tracks = data.forcing_tracks
    source.data.forced_energy.n_samples = data.n_samples
    outputs = _energy_values(source)
    allowance = _array(data.allowance_tracks, (data.n_samples,))
    summary = _expected_summary(outputs, allowance)
    _write(data.out_summary, summary)
    if checkpoints:
        points = _array(data.checkpoints, (data.n_checkpoints,))
        work = np.array([0.0 if point == 0 else outputs["work"][point - 1]
                         for point in points])
        _write(data.out_checkpoint_work, work)
    return 0


def run_reference_jobs(symbol, jobs, count, options, statuses):
    for index in range(count):
        job = jobs[index]
        kind = abi.PbrJobKind(job.kind)
        code = _execute_reference(symbol, job, kind)
        statuses[index] = code
    return 0


def _execute_reference(symbol, job, kind):
    handlers = {
        abi.PbrJobKind.PREPARE_IMPACT_PULSES: _prepare,
        abi.PbrJobKind.IMPACT: _impact,
        abi.PbrJobKind.PULSE_BANK: _bank,
        abi.PbrJobKind.CONTINUOUS_BANK: lambda s, j: _bank(s, j, True),
        abi.PbrJobKind.FORCED_AUDIO: lambda s, j: _bank(s, j, forced=True),
        abi.PbrJobKind.MODAL_ENERGY: lambda s, j: _energy(s, j, modal=True),
        abi.PbrJobKind.FORCED_ENERGY: _energy,
        abi.PbrJobKind.FORCED_SUMMARY: _summary,
        abi.PbrJobKind.FORCED_CHECKPOINTS: lambda s, j: _summary(s, j, True),
    }
    handler = handlers.get(kind)
    return -1 if handler is None else handler(symbol, job)
