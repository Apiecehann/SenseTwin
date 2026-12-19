"""Check stationary pressure against analytic retarded modal motion."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import (
    C_AIR, RHO_AIR, SR,
)
from sensetwin.sensors.audio.pbr_engine.physics.point_arrivals import (
    arrivals,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.render.point_readout import (
    _add, _jobs, _retarded,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from test_native_forced import _state_matrices
from test_native_parity import native_lib
from test_point_readout import _mics, _trial
from test_point_trial import scene


def _source(hz=32.):
    surface = SurfaceAperture(
        [[0., 0., 0.]], [2.], [(hz, 4.)], lambda i, x: np.ones(len(x)))
    return SimpleNamespace(apertures=(surface,), frequencies=np.array([hz]),
                           blocks=(np.array([[3.]]),), scale=2.)


def _run(lib, delay, hz, force, opening, decay=4.):
    distance = delay * C_AIR / SR
    source = _source(hz)
    bank = SimpleNamespace(
        frequency_hz=source.frequencies, rt60_s=np.array([decay]),
        mass_kg=np.ones(1), radiation_gain=np.ones(1, complex))
    compiled = SimpleNamespace(bank=bank, radiation_source=source)
    loads = {1: SimpleNamespace(normal=force[None], friction=0.)}
    jobs = _jobs(compiled, 0, slice(0, len(force)), loads, opening,
                 {"mic": (0., 0., distance)})
    NativeBatch(lib).run(jobs.values())
    (_, _, offset), job = next(iter(jobs.items()))
    wave = _retarded(job) * distance / (RHO_AIR * 3 * hz)
    return offset, wave, np.array([job._final_q, job._final_v])


def _impulse(lib, delay, size):
    force = np.eye(24)[0] * SR
    state = np.zeros((2, 1))
    waves = []
    out = np.zeros(24)
    for start in range(0, len(out), size):
        chunk = force[start:start + size]
        offset, wave, state = _run(lib, delay, 20000., chunk, state)
        waves.append((offset, wave))
        pending = []
        for offset, wave in waves:
            _add(out[start:start + size], pending, offset, wave)
        waves = pending
    return out


def _velocity(t):
    if t <= 0:
        return 0.
    row = (20000., 4.)
    _, _, step = _state_matrices(row, SR / min(t, 1.))
    if t <= 1.:
        return SR * step[1]
    _, free, _ = _state_matrices(row, SR / (t - 1.))
    return SR * (free @ step)[1]


_MM = SR / (1000 * C_AIR)


@pytest.mark.parametrize("size", [1, 3, 8, 24])
@pytest.mark.parametrize("delay", [
    _MM, 7.15 * _MM, 13.25, 12., 12. - 1e-8, 12. + 1e-8,
])
def test_impulse(native_lib, size, delay):
    actual = _impulse(native_lib, delay, size)
    assert not actual[:int(np.ceil(delay))].any()
    expected = [_velocity(i - delay) for i in range(24)]
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("hz", [500., 10000., 20000., 23500.])
@pytest.mark.parametrize("delay", [_MM, 7.15 * _MM, 12., 13.25])
def test_tone(native_lib, hz, delay):
    omega = 2 * np.pi * hz
    gamma = np.log(1000.) / 4
    pole = complex(-gamma, np.sqrt(omega**2 - gamma**2))
    state = np.array([[1 / pole], [1.]])
    force = np.zeros(96)
    start, real, _ = _run(native_lib, delay, hz, force, state.real.copy())
    _, imag, _ = _run(native_lib, delay, hz, force, state.imag.copy())
    time = (start + np.arange(len(real))) / SR
    gain = (real + 1j * imag) / np.exp(pole * time)
    error = gain / np.exp(-pole * delay / SR)
    np.testing.assert_allclose(abs(error), 1., atol=1e-12, rtol=0.)
    np.testing.assert_allclose(np.angle(error), 0., atol=1e-12)


@pytest.mark.parametrize("ratio", [.01, 1., 2.])
def test_constant_load_equilibrium(native_lib, ratio):
    omega = 2 * np.pi * 500
    decay = np.log(1000.) / (omega * ratio)
    opening = np.array([[1. / omega**2], [0.]])
    _, wave, _ = _run(native_lib, _MM, 500., np.ones(16), opening, decay)
    np.testing.assert_allclose(wave, 0., atol=1e-16)


def test_independent_mic_history(native_lib, scene):
    both = _mics(scene)
    one = replace(both, microphones=both.microphones[1:])
    a = _trial(native_lib, {0: both})
    b = _trial(native_lib, {0: one})
    assert a.state == b.state
    tails = a.pending[0, "far"]
    assert tails and all(not x.flags.writeable for _, x in tails)
    x = _trial(native_lib, {0: both}, previous=a)
    y = _trial(native_lib, {0: one}, previous=b)
    np.testing.assert_array_equal(x.pressure[0, "far"], y.pressure[0, "far"])
    assert x.state == y.state


def test_invalid_paths():
    with pytest.raises(ValueError, match="nonzero distance"):
        arrivals(_source(), (0., 0., 0.), np.ones(1))
    source = _source()
    source.apertures = (None,)
    source.fallback_amplitudes = ([1.],)
    with pytest.raises(ValueError, match="fallback"):
        arrivals(source, (0., 0., 1.), np.ones(1))
