"""Electrical calibration and causal streaming checks."""
import math

import numpy as np
import pytest

from sensetwin.sensors.audio.acquisition import Acquisition
from sensetwin.sensors.audio.microphone_models import resolve_microphone

MODEL = "empirical_reference"


def _quiet(**kwargs):
    return resolve_microphone(MODEL, {"noise_rms_pa": 0, **kwargs})


def test_sine_calibration_and_preamp():
    phase = 2 * np.pi * np.arange(480) / 48
    pressure = 2 * np.sin(phase)
    channels = [_quiet(), _quiet(gain_db=0, full_scale_v=2)]
    block = Acquisition(channels).process([pressure, pressure])
    expected = np.array([pressure * 0.1, pressure * 0.005])
    np.testing.assert_allclose(block.samples, expected, atol=2**-24, rtol=0)


def test_signed_rails_and_ties():
    model = _quiet(sensitivity_v_pa=1, gain_db=0, bits=4)
    block = Acquisition([model]).process([[-2, -1, 0, 1/16, 3/16, 1, 2]])
    expected = np.array([[-8, -8, 0, 0, 2, 7, 7]])
    np.testing.assert_array_equal(block.codes, expected)
    np.testing.assert_array_equal(block.samples, expected / 8)


def test_silent_noise_and_reset():
    model = resolve_microphone(MODEL)
    adc = Acquisition([model, model], seed=17)
    quiet = np.zeros((2, 48000))
    block = adc.process(quiet)
    assert block.samples.std() == pytest.approx(4e-5, rel=0.02)
    assert abs(np.corrcoef(block.samples)[0, 1]) < 0.02
    adc.reset()
    np.testing.assert_array_equal(adc.process(quiet).codes, block.codes)


def test_filter_tail_and_override_isolation():
    taps = [1, 0.5, -0.25]
    model = _quiet(response_fir=taps)
    taps.clear()
    adc = Acquisition([model, _quiet()])
    adc.process([[5], [5]])
    tail = adc.process(np.zeros((2, 2)))
    np.testing.assert_array_equal(tail.samples, [[0.25, -0.125], [0, 0]])
    adc.reset()
    assert not adc.process(np.zeros((2, 2))).codes.any()


def test_arbitrary_blocks_match_one_pass():
    model = resolve_microphone(MODEL, {"response_fir": (0.3, 0.7, -0.1)})
    adc = Acquisition([model, model])
    data = np.random.default_rng(9).normal(size=(2, 403))
    expected = adc.process(data)
    adc.reset()
    blocks = np.split(data, [1, 2, 203, 261, 402], axis=1)
    codes = np.hstack([adc.process(row).codes for row in blocks])
    np.testing.assert_array_equal(codes, expected.codes)


def test_second_channel_overflow_does_not_publish_first():
    model = resolve_microphone(MODEL, {"response_fir": [2, 1]})
    adc = Acquisition([model, model])
    good = np.ones((2, 100))
    adc.process(good)
    with pytest.raises(FloatingPointError):
        adc.process([[1], [1e308]])
    retried = adc.process(good)
    adc.reset()
    adc.process(good)
    np.testing.assert_array_equal(retried.codes, adc.process(good).codes)


@pytest.mark.parametrize("data", [[], [[]], [[1], [1]], [[math.nan]], [1]])
def test_invalid_pressure(data):
    with pytest.raises(ValueError):
        Acquisition([_quiet()]).process(data)


@pytest.mark.parametrize("model", [None, "", "unknown"])
def test_explicit_model(model):
    with pytest.raises(ValueError):
        resolve_microphone(model)


@pytest.mark.parametrize("changes", [
    {"bits": True}, {"bits": 33}, {"polar_pressure": 2},
    {"model": MODEL}, {"gain_db": math.inf}, {"mystery": 1},
    {"response_fir": []}, {"full_scale_v": 0}, {"sensitivity_v_pa": -1},
    {"noise_rms_pa": -1}, {"gain_db": 1e5}, {"response_fir": [math.nan]},
])
def test_invalid_overrides(changes):
    with pytest.raises(ValueError):
        resolve_microphone(MODEL, changes)
