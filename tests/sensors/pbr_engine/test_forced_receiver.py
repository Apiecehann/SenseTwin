"""Continuous receiver on a full-spectrum held-force bank."""

import numpy as np
import pytest
from scipy.linalg import expm

from receiver_reference import _aperture
from test_native_forced import _invoke_audio, _mode, native_lib, SR


def _reference(row, quad, drive, velocity):
    hz, rt60, _, gain = row
    omega = 2 * np.pi * hz
    gamma = np.log(1000.) / rt60
    # Evolve [omega*q, v, u/omega] with constant u on each hold.
    system = np.array([[0., omega, 0.],
                       [-omega, -2 * gamma, omega],
                       [0., 0., 0.]]) / SR
    step = expm(system)
    time, kernel = _aperture(64)
    gain_row = gain * np.eye(3)[1] + quad * system[1] * SR / omega
    taps = kernel @ (gain_row @ expm(time[:, None, None] * system))
    out = np.zeros(len(drive) + 96)
    state = np.array([0., velocity, 0.])
    for i, value in enumerate(drive):
        state[2] = value / omega
        out[i + 1:i + 97] += taps @ state
        state = step @ state
    return out[:len(drive)]


@pytest.mark.parametrize("ratio", [.01, 1., 1.8])
def test_forced_receiver_integrates_both_modes(native_lib, ratio):
    modes = np.vstack((_mode(), _mode(ratio, 79000.)))
    quad = np.array([-.4, .7])
    drive = np.zeros((2, 240))
    drive[:, 7:106] = 10000.
    velocity = np.array([.02, -.4])
    audio = np.zeros(drive.shape[1])
    assert _invoke_audio(native_lib, modes, quad, np.zeros(2), velocity,
                         None, None, 0, drive, audio) == 0
    expected = sum(_reference(*args) for args in zip(
        modes, quad, drive, velocity, strict=True))
    np.testing.assert_allclose(audio, expected, rtol=1e-10, atol=1e-13)
