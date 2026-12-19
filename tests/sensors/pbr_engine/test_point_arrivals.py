"""Check causal arrival taps independently of modal playback."""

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
from sensetwin.sensors.audio.pbr_engine.render.point_readout import _add
from test_native_parity import native_lib
from test_point_readout import _mics, _trial
from test_point_trial import scene


def _source():
    surface = SurfaceAperture(
        [[0., 0., 0.]], [2.], [(32., 4.)], lambda i, x: np.ones(len(x)))
    return SimpleNamespace(apertures=(surface,), frequencies=np.array([32.]),
                           blocks=(np.array([[3.]]),), scale=2.)


def _impulse(delay, size):
    distance = delay * C_AIR / SR
    taps = arrivals(_source(), (0., 0., distance))
    waves = [(offset, gain) for offset, gain in taps.items()]
    out = np.zeros(24)
    for start in range(0, len(out), size):
        pending = []
        for offset, gain in waves:
            _add(out[start:start + size], pending, offset, gain)
        waves = pending
    assert not waves
    return out * distance / (RHO_AIR * 96.)


@pytest.mark.parametrize("size", [1, 3, 8, 24])
def test_impulse(size):
    expected = np.zeros(24)
    expected[14:16] = (1.75, -.75)
    np.testing.assert_allclose(_impulse(13.25, size), expected)
    np.testing.assert_allclose(_impulse(12., size), np.eye(24)[12],
                               atol=1.e-14)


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
        arrivals(_source(), (0., 0., 0.))
    source = _source()
    source.apertures = (None,)
    source.fallback_amplitudes = ([1.],)
    with pytest.raises(ValueError, match="fallback"):
        arrivals(source, (0., 0., 1.))
