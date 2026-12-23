"""Check full-band contact motion, receiver, guide work and checkpoints."""

import os

import numpy as np
import pytest
from scipy.signal import butter, sosfilt

from sensetwin.sensors.audio.online_pbr import contact_renderer
from sensetwin.sensors.audio.pbr_engine.render import sdt_batch

from test_lugre_bank import _energy
from test_lugre_warp import (
    PARAMS, _gpu, _host, cuda_runtime, oracle,
)

RATE = 48000.
BANK = np.array([[13., .25, .4, 1.], [850., .2, .6, .5],
                 [32000., .08, .3, .85]])


def _drive():
    slip = np.linspace(.08, .26, 192)
    normal = np.full_like(slip, 2.)
    normal[77:95] = 0.
    return slip, normal


def _reference(oracle, steps):
    slip, normal = _drive()
    tracks = np.repeat(slip, steps), np.repeat(normal, steps)
    params = np.array(list(PARAMS.values()))
    audio, state, scalars, work = oracle(
        *tracks, BANK, params, RATE * steps, work=True)
    sos = butter(48, .84 / steps, output="sos")
    received = sosfilt(sos, audio)[steps - 1::steps]
    return received, state, scalars, work


def test_pinned_refinement(oracle):
    coarse, fine, finer = [_reference(oracle, s) for s in (64, 128, 256)]
    for measure in (lambda x: x[0], lambda x: x[3],
                    lambda x: _energy(BANK, x[1])):
        a, b, c = [measure(x) for x in (coarse, fine, finer)]
        first = np.linalg.norm(a - b)
        second = np.linalg.norm(b - c)
        assert second < first
        assert first < .0001 * np.linalg.norm(c)
        assert second < .00005 * np.linalg.norm(c)
    assert finer[3] > 0.


def test_refined_modal_state_and_receiver(cuda_runtime, oracle):
    torch, _ = cuda_runtime
    slip, normal = _drive()
    expected = _reference(oracle, 64)
    result = _gpu(torch, slip, normal, BANK)
    audio, state, scalars = _host(result)
    assert np.all(_energy(BANK, state) > 0.)
    for value, ref in zip((audio, state, scalars), expected[:3]):
        np.testing.assert_allclose(value, ref, rtol=2.e-7, atol=2.e-11)
    start = _gpu(torch, slip[:83], normal[:83], BANK)
    end = _gpu(torch, slip[83:], normal[83:], BANK, initial=start.state)
    np.testing.assert_array_equal(_host(end)[0], audio[83:])
    np.testing.assert_array_equal(_host(end)[1], state)
    np.testing.assert_array_equal(_host(end)[2], scalars)


def _native(bank):
    if not os.getenv("SENSETWIN_PBR_SDT_LIBRARY"):
        pytest.skip("requires the SDT-enabled production bridge")
    slip, load = _drive()
    freq, rt60, mass, gains = np.ascontiguousarray(bank.T)
    fields = dict(
        PARAMS, frequency_hz=freq, rt60_s=rt60, modal_mass_kg=mass,
        gains=gains, n_modes=len(bank), seed=7, slip_vel_m_s=slip,
        normal_force_n=load)
    return sdt_batch.lugre(contact_renderer(), fields, np.zeros_like(slip))


@pytest.mark.parametrize("count", [1, 3])
def test_native_low_and_ultrasonic(cuda_runtime, count):
    torch, _ = cuda_runtime
    modes = BANK[:count]
    expected = _host(_gpu(torch, *_drive(), modes))[0]
    actual = _native(modes)
    np.testing.assert_allclose(actual, expected, rtol=2.e-7, atol=2.e-11)
    clamped = modes.copy()
    clamped[:, 0] = np.clip(clamped[:, 0], 30., .44 * RATE)
    assert np.linalg.norm(_native(clamped) - actual) > (
        .001 * np.linalg.norm(actual))


def test_only_receiver_rejects_ultrasonic_motion(cuda_runtime):
    torch, _ = cuda_runtime
    bank = BANK[-1:].copy()
    bank[0, 1] = 1.
    slip = np.full(2048, .2)
    normal = np.zeros_like(slip)
    normal[:10] = 2.
    audio, state, _ = _host(_gpu(torch, slip, normal, bank))
    speed = np.sqrt(2 * _energy(bank, state)[0] / bank[0, 2])
    assert speed > 1.e-6
    assert np.max(np.abs(audio[-256:])) < speed * 1.e-6


def test_unresolved_rate_fails():
    modes = BANK.copy()
    modes[-1, 0] = 1.e20
    with pytest.raises(RuntimeError, match="SDT_LUGRE"):
        _native(modes)
