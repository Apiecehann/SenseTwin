"""Native filter parity at stream boundaries and across state handoffs."""

import numpy as np
import pytest
from scipy import signal

from sensetwin.sensors.audio.pbr_engine.core import filters
from sensetwin.sensors.audio.pbr_engine.extraction import dsp


@pytest.mark.parametrize("order", [1, 2, 3, 4])
@pytest.mark.parametrize("kind,edge", [
    ("high", 260.), ("low", 1200.), ("bandpass", (420., 1550.)),
    ("bandpass", (120., 12000.)),
])
def test_sections(order, kind, edge):
    options = dict(fs=48000, output="sos")
    sos = filters.butter(order, edge, kind, **options)
    reference = signal.butter(order, edge, kind, **options)
    x = np.random.default_rng(24).normal(size=5000)
    y = signal.sosfilt(reference, x)
    state = np.zeros((len(sos), 2))
    first, state = filters.sosfilt(sos, x[:731], zi=state)
    second, state = filters.sosfilt(sos, x[731:], zi=state)
    np.testing.assert_allclose(np.r_[first, second], y, atol=1.e-11)
    full = filters.sosfilt(sos, x)
    np.testing.assert_array_equal(np.r_[first, second], full)


def test_drive_state():
    rng = np.random.default_rng(63)
    x = rng.normal(size=4200)
    args = ([.25, .5], [1., -.85, .2], x)
    init = rng.normal(size=2)
    y, final = filters.lfilter(*args, zi=init)
    expected, state = signal.lfilter(*args, zi=init)
    np.testing.assert_allclose(y, expected, atol=1.e-14)
    np.testing.assert_allclose(final, state)


@pytest.mark.parametrize("pole", [.4, .4 + .3j])
def test_filter_denominator_and_state(pole):
    x = np.random.default_rng(25).normal(size=63)
    args = ([.5], [3., -pole], x)
    actual = filters.lfilter(*args, zi=[.2])
    expected = signal.lfilter(*args, zi=[.2])
    for result, target in zip(actual, expected):
        np.testing.assert_allclose(result, target, rtol=1.e-14, atol=1.e-15)


def test_sparse_causal_and_full_convolution():
    rng = np.random.default_rng(66)
    x = rng.normal(size=2400)
    b = filters.firwin(301, 250., fs=48000)
    np.testing.assert_allclose(b, signal.firwin(301, 250., fs=48000))
    y = filters.lfilter(b, [1.], x)
    np.testing.assert_array_equal(y[:600], filters.lfilter(b, [1.], x[:600]))
    np.testing.assert_allclose(y, signal.lfilter(b, [1.], x), atol=1.e-14)
    result = filters.fftconvolve(x, b, mode="same")
    np.testing.assert_allclose(result, np.convolve(x, b, "same"), atol=1.e-14)


def test_causal_hold_at_duplicate_time():
    times = np.array([.25, .25, .5, .75])
    samples = np.array([1., 2., np.nan, 3.])
    y = dsp._causal_hold_to_48k(times, samples, 5, sr=4, pre_val=-1.)
    np.testing.assert_array_equal(y, [-1., 2., 0., 3., 3.])


def test_invalid_normal_rejects_contact_work():
    from sensetwin.sensors.audio.pbr_engine.core.contact_work import (
        signed_work_j,
    )
    points = {
        "normal_a_to_b": np.zeros((1, 3)),
        "force_on_body0_world_n": np.ones((1, 3)),
        "relative_velocity_m_s": np.ones((1, 3)),
        "torque_on_body0_contact_nm": np.ones((1, 3)),
        "relative_angular_velocity_rad_s": np.ones((1, 3)),
        "duration_s": np.array([.01]),
        "point_count": np.array([1]),
    }
    with pytest.raises(ValueError, match="non-finite contact work"):
        signed_work_j(points)
