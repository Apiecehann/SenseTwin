"""Stationary readouts of one accepted shared-bank trajectory."""

from dataclasses import dataclass

import numpy as np

from ..physics.point_arrivals import arrivals
from .friction_batch import _ForcedWindow, _forced_job
from .listener import _specs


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
    yield from _listener_gains(compiled.radiation_source, receivers)


def _listener_gains(source, receivers):
    for name, position in receivers.items():
        for delay, gain in arrivals(source, position).items():
            yield name, delay, gain


def _validated(bank, gain):
    if gain.shape != bank.frequency_hz.shape or not np.isfinite(gain).all():
        raise ValueError("invalid modal gains")
    return gain.real.copy(), gain.imag.copy(), 0


def _jobs(compiled, key, span, sources, initial, receivers):
    bank = compiled.bank
    if not len(bank.mass_kg):
        return {}
    drive = _drive(bank, span, sources)
    opening = _Playback({key: initial})
    jobs = {}
    for name, delay, gain in _gains(compiled, receivers):
        gains = _validated(bank, gain)
        window = _ForcedWindow(bank, drive, span.start, span.start, span.stop,
                               gains, key)
        jobs[key, name, delay] = _forced_job(opening, window)
    return jobs


def _compare(job, terminal):
    final = np.array([job._final_q, job._final_v])
    if not np.array_equal(final, terminal):
        raise ValueError("native playback diverged from measured trajectory")


def _mix(jobs, measurement, audio, pressure, previous):
    pending = {key: [] for key in pressure}
    _carry(pressure, pending, getattr(previous, "pending", {}))
    for (key, name, delay), job in jobs.items():
        _compare(job, measurement.terminal[key])
        if name is None:
            audio[key] = job._audio_output
        else:
            mic = key[0], name
            _add(pressure[mic], pending[mic], delay, job._audio_output)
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
    jobs, audio = _prepare(basis, span, drives, initial, receivers)
    if jobs:
        batch.run(jobs.values())
    pending = _mix(jobs, measurement, audio, pressure, previous)
    _finite(pressure)
    return audio, pressure, pending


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
    return readout(batch, basis, span, drives, initial, measurement, scenes)[0]
