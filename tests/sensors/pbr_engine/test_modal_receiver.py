"""Causal pre-sampling integration for rigid modal pressure."""
import numpy as np
import pytest

from receiver_reference import observe
from reference_kernel import ReferenceSymbol
from sensetwin.sensors.audio.pbr_engine.render.rigid.receiver import (
    pressure,
)
from test_native_additive_bank import _invoke_additive
from test_native_parity import SR, _buffers, _case, _invoke, native_lib


def _single(lib, hz, n=1024, start=0):
    modes = np.array([[hz, .2, 1., 1.]])
    pulses = np.zeros((1, 128))
    pulses[0, 0] = SR
    events = _case()["event"]
    events[0, 0] = start / SR
    audio = np.zeros(n)
    assert _invoke_additive(
        lib, modes, None, np.ones(1), np.array([.3]), 0,
        np.ones((1, 1)), events, np.ones(n), audio, pulses) == 0
    return audio


@pytest.mark.parametrize("hz", [
    1000., 19800., 21250., 23999., 24000., 24001., 48000., 424034.,
])
def test_modal_receiver_resolves_intersample_motion(native_lib, hz):
    gamma = np.log(1000.) / .2
    time = np.arange(1024) / SR
    state = np.exp((-gamma + 2j * np.pi * hz) * time)
    args = state, hz, gamma, SR, 1., .3
    expected = observe(*args, order=128)
    coarse = observe(*args, order=64)
    actual = _single(native_lib, hz)
    fallback = pressure(hz, .2, np.ones(1), 1. + .3j, 1024)
    for signal in (coarse, actual, fallback):
        np.testing.assert_allclose(signal, expected, atol=2e-11, rtol=0.)


def test_ultrasonic_transient_survives_without_folded_tone(native_lib):
    ultrasonic = _single(native_lib, 47000.)
    audible = _single(native_lib, 1000.)
    assert np.max(abs(ultrasonic[:96])) > .001
    ratio = np.linalg.norm(ultrasonic[96:]) / np.linalg.norm(audible[96:])
    assert ratio < 1e-5


def test_pulse_bank_resumes_from_original_event_history(native_lib):
    signal = _single(native_lib, 24250., start=96)
    assert not signal[:97].any()
    prefix = _single(native_lib, 24250., n=128, start=96)
    resumed = _single(native_lib, 24250., n=928)
    np.testing.assert_array_equal(prefix, signal[:128])
    np.testing.assert_array_equal(resumed[32:], signal[128:])


def test_mixed_spectrum_leaves_driving_pulses_unchanged(native_lib):
    case = _case()
    baseline, mixed, reference = _buffers(), _buffers(), _buffers()
    assert _invoke(native_lib, case, baseline) == 0
    case["modes_a"][1, 0] = 123456.
    assert _invoke(native_lib, case, mixed) == 0
    assert _invoke(ReferenceSymbol(), case, reference) == 0
    for key in ("force", "df", "pulses", "derivatives"):
        np.testing.assert_array_equal(mixed[key], baseline[key])
    np.testing.assert_allclose(
        mixed["audio"], reference["audio"], rtol=0., atol=1e-11)


def test_moving_readout_integrates_gain_before_sampling(native_lib):
    n = 1024
    modes = np.array([[32000., .2, 1., 1.], [700., .3, .4, 1.]])
    time = np.arange(n) / SR
    gain = np.exp(2j * np.pi * np.outer([-300., 30.], time))
    pulses = np.zeros((1, 512))
    pulses[0, [0, 125, 280]] = [SR, -SR, .3 * SR]
    signals = []
    for library in (native_lib, ReferenceSymbol()):
        audio = np.zeros(n)
        assert _invoke_additive(
            library, modes, None, gain.real.copy(), gain.imag.copy(), n,
            np.ones((1, 2)), _case()["event"], np.linspace(1., .98, n),
            audio, pulses) == 0
        signals.append(audio)
    np.testing.assert_allclose(*signals, atol=2e-11, rtol=0.)
