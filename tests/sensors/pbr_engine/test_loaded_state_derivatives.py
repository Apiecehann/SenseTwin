"""Exact loaded-state derivatives for acoustic and disk pressure channels."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from sensetwin.sensors.audio.pbr_engine.core.constants import RHO_AIR
from sensetwin.sensors.audio.pbr_engine.physics.loaded.kernels import (
    _state_step,
)
from sensetwin.sensors.audio.pbr_engine.physics.loaded.receiver_loaded import (
    _forcing_at,
    _sample_segment,
)


def _system():
    stiffness = np.diag([9.0, 4.0])
    damping = np.diag([0.4, 0.2])
    drive = np.array([[1.0, 0.0], [0.0, -2.0]])
    return stiffness, damping, drive


def _reference(stiffness, damping, drive, values, state, sr):
    """Independent augmented exponential for one constant ZOH interval."""
    n = stiffness.shape[0]
    ports = drive.shape[1]
    system = np.zeros((2*n + ports, 2*n + ports))
    system[:n, n:2*n] = np.eye(n)
    system[n:2*n, :n] = -stiffness
    system[n:2*n, n:2*n] = -damping
    system[n:2*n, 2*n:] = drive
    augmented = np.r_[state, values]
    return (expm(system/sr) @ augmented)[:2*n]


def test_loaded_pressure_uses_the_exact_state_derivative():
    stiffness, damping, drive = _system()
    sr, omega = 1000.0, np.array([3.0])
    initial = np.array([0.2, -0.1, 0.3, 0.4])
    values = np.array([2.0, -0.5])
    step, responses = _state_step(stiffness, damping, drive, sr)
    state = step @ initial + responses @ values
    accel = drive @ values - stiffness @ state[:2] - damping @ state[2:]
    readout = np.array([1.0])
    quadrature = np.array([0.7])
    expected = readout @ state[2:3] + quadrature/omega @ accel[:1]
    audio = np.zeros(1)
    event = {"g_start": 0, "force": np.array([2.0]),
             "native": np.array([-0.5]), "has_fronts": False,
             "port": np.array([1.0])}
    _sample_segment(
        initial, audio, 0, 1, [0], [event], step, responses,
        readout, quadrature, omega, sr, None, None, 0.0, 1.0,
        stiffness, damping, drive,
    )
    assert audio[0] == pytest.approx(expected, rel=1.0e-13)
    np.testing.assert_allclose(state, _reference(
        stiffness, damping, drive, values, initial, sr), rtol=1.0e-13)


def test_front_subtraction_is_only_in_the_acoustic_modal_channel():
    values, front = _forcing_at(0, [0], [{
        "g_start": 0, "force": np.array([2.0]),
        "native": np.array([3.0]), "has_fronts": True,
        "port": np.array([0.25, -0.5]),
    }])
    np.testing.assert_array_equal(values, [2.0, 3.0])
    np.testing.assert_array_equal(front, [0.75, -1.5])


def test_disk_patch_uses_complete_board_and_tip_accelerations():
    stiffness, damping, drive = _system()
    sr = 1000.0
    state = np.array([0.2, -0.1, 0.3, 0.4])
    values = np.array([2.0, -0.5])
    accel = drive @ values - stiffness @ state[:2] - damping @ state[2:]
    port = np.array([0.6])
    radius, tip_scale = 0.02, 1.5
    expected = (RHO_AIR*radius**2/2.0
                * (accel[-1]*tip_scale - port @ accel[:1]))
    patch = np.zeros(1)
    event = {"g_start": 0, "force": np.array([2.0]),
             "native": np.array([-0.5]), "has_fronts": False,
             "port": np.array([0.6])}
    _sample_segment(
        state, np.zeros(1), 0, 1, [0], [event], np.eye(4), np.zeros((4, 2)),
        np.zeros(1), np.zeros(1), np.ones(1), sr, patch, port,
        radius, tip_scale, stiffness, damping, drive,
    )
    assert patch[0] == pytest.approx(expected, rel=1.0e-13)
