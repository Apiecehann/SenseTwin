"""Stationary readouts of one accepted shared-bank trajectory."""

from dataclasses import dataclass

import numpy as np

from ..core.constants import LOG_RT60_AMPLITUDE_RATIO
from ..physics.point_arrivals import arrivals
from .friction_batch import _ForcedWindow, _forced_job
from .listener import _specs
from .native_interval import IntervalMeasurement


@dataclass
class _Playback:
    modal_state: dict


def _receivers(scene):
    if scene is None:
        return {}
    specs = _specs(scene.microphones)
    if any(spec.parent_id for spec in specs):
        raise ValueError("expected stationary world microphones")
    return {s.id: scene.frame.point(s.pose.position) for s in specs}


def _drive(bank, span, sources):
    # Match shared_work.hpp addition order before mass normalization.
    drive = np.zeros((len(bank.mass_kg), span.stop - span.start))
    for source in sources.values():
        drive += source.normal
        drive += source.friction
    return drive / bank.mass_kg[:, None]


def _gains(compiled, receivers):
    if not receivers:
        yield None, 0, compiled.bank.radiation_gain
        return
    yield from _listener_gains(compiled, receivers)


def _listener_gains(compiled, receivers):
    source = compiled.radiation_source
    decay = compiled.bank.rt60_s
    for name, position in receivers.items():
        for delay, gain in arrivals(source, position, decay).items():
            yield name, delay, gain


def _validated(bank, gain):
    if gain.shape != bank.frequency_hz.shape or not np.isfinite(gain).all():
        raise ValueError("invalid modal gains")
    return gain.real.copy(), gain.imag.copy(), 0


def _jobs(compiled, key, span, sources, initial, receivers):
    gains = _gains(compiled, receivers)
    return playback(compiled.bank, key, span, sources, initial, gains)


def playback(bank, key, span, sources, initial, channels):
    if not len(bank.mass_kg):
        return {}
    drive = _drive(bank, span, sources)
    opening = _Playback({key: initial})
    jobs = {}
    for name, delay, gain in channels:
        gains = _validated(bank, gain)
        window = _ForcedWindow(bank, drive, span.start, span.start, span.stop,
                               gains, key)
        job = _forced_job(opening, window)
        job._opening = initial
        jobs[key, name, delay] = job
    return jobs


def _compare(job, terminal):
    final = np.array([job._final_q, job._final_v])
    if not np.array_equal(final, terminal):
        raise ValueError("native playback diverged from measured trajectory")


def _retarded(job):
    window = job._window
    bank = window.bank
    omega = 2 * np.pi * bank.frequency_hz
    gamma = LOG_RT60_AMPLITUDE_RATIO / bank.rt60_s
    q, v = job._opening
    real, imag, _ = window.gains
    force = window.drive
    acceleration = force[:, 0] - 2 * gamma * v - omega**2 * q
    wave = np.empty_like(job._audio_output)
    wave[0] = real @ v + imag @ (acceleration / omega)
    # Native acceleration at the preceding close uses the old load.
    correction = (imag / omega) @ np.diff(force, axis=1)
    wave[1:] = job._audio_output[:-1] + correction
    return wave


def _mix(jobs, measurement, audio, pressure, previous):
    pending = {key: [] for key in pressure}
    _carry(pressure, pending, getattr(previous, "pending", {}))
    for (key, name, delay), job in jobs.items():
        _compare(job, measurement.terminal[key])
        if name is None:
            audio[key] = job._audio_output
        else:
            mic = key[0], name
            _add(pressure[mic], pending[mic], delay, _retarded(job))
    return {key: tuple(rows) for key, rows in pending.items()}


def _carry(pressure, pending, prior):
    for mic, waves in prior.items():
        for delay, wave in waves:
            _add(pressure[mic], pending[mic], delay, wave)


def _add(out, pending, delay, wave):
    if not np.isfinite(wave).all():
        raise ValueError("nonfinite delayed pressure")
    n = min(len(wave), max(0, len(out) - delay))
    out[delay:delay + n] += wave[:n]
    if n < len(wave):
        tail = wave[n:].copy()
        tail.setflags(write=False)
        pending.append((max(0, delay - len(out)), tail))


def _finite(pressure):
    if not all(np.isfinite(row).all() for row in pressure.values()):
        raise ValueError("nonfinite microphone pressure")


def readout(batch, basis, span, drives, initial, measurement, scenes,
            previous=None):
    """Return diagnostic bank audio or coherent pressure per world."""
    receivers = {w: _receivers(scene) for w, scene in scenes.items()}
    count = span.stop - span.start
    pressure = {(w, name): np.zeros(count)
                for w, mics in receivers.items() for name in mics}
    if isinstance(measurement, IntervalMeasurement):
        return _sampled(basis, span, drives, measurement, previous,
                        receivers, pressure)
    jobs, audio = _prepare(basis, span, drives, initial, receivers)
    if jobs:
        batch.run(jobs.values())
    pending = _mix(jobs, measurement, audio, pressure, previous)
    _finite(pressure)
    return audio, pressure, pending


def _sampled(basis, span, drives, result, previous, receivers, pressure):
    audio = {}
    pending = {key: [] for key in pressure}
    _carry(pressure, pending, getattr(previous, "pending", {}))
    for key, compiled in basis.items():
        mics = receivers[key[0]]
        if mics:
            _emit(key, compiled, result.motion[key], mics, pressure, pending)
        else:
            audio[key] = _audio(compiled.bank, result, key, span, drives)
    _finite(pressure)
    _finite(audio)
    return audio, pressure, {k: tuple(v) for k, v in pending.items()}


def _audio(bank, result, key, span, drives):
    motion = result.motion[key]
    if getattr(result, "averaged", False):
        real, imag, _ = _validated(bank, bank.radiation_gain)
        return real @ motion.real + imag @ motion.imag
    return _diagnostic(bank, motion, result.terminal[key], span,
                       drives.get(key, {}))


def _emit(key, compiled, motion, mics, pressure, pending):
    if not len(motion):
        return
    for name, delay, gain in _listener_gains(compiled, mics):
        mic = key[0], name
        real, imag, _ = _validated(compiled.bank, gain)
        wave = real @ motion.real + imag @ motion.imag
        _add(pressure[mic], pending[mic], delay, wave)


def _diagnostic(bank, motion, terminal, span, drives):
    # The legacy bank diagnostic samples closes under the preceding load.
    real, imag, _ = _validated(bank, bank.radiation_gain)
    force = _drive(bank, span, drives)
    omega = 2 * np.pi * bank.frequency_hz
    gamma = LOG_RT60_AMPLITUDE_RATIO / bank.rt60_s
    q, v = terminal
    acceleration = force[:, -1] - 2 * gamma * v - omega**2 * q
    wave = np.empty(span.stop - span.start)
    correction = (imag / omega) @ np.diff(force, axis=1)
    wave[:-1] = (real @ motion.real[:, 1:] + imag @ motion.imag[:, 1:]
                 - correction)
    wave[-1] = real @ v + imag @ (acceleration / omega)
    return wave


def _prepare(basis, span, drives, initial, receivers):
    jobs, audio = {}, {}
    for key, compiled in basis.items():
        mics = receivers[key[0]]
        if not mics:
            audio[key] = np.zeros(span.stop - span.start)
        jobs.update(_jobs(compiled, key, span, drives.get(key, {}),
                          initial[key], mics))
    return jobs, audio


def _verify(batch, basis, span, drives, initial, measurement):
    scenes = dict.fromkeys(key[0] for key in basis)
    result = readout(batch, basis, span, drives, initial, measurement, scenes)
    return result[0]
