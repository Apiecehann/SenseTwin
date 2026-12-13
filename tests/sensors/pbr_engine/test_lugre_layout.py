"""Coefficient-layout and multi-mode regressions for the SDT LuGre recurrence."""
from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from sensetwin.sensors.audio.pbr_engine.physics import lugre_warp
from sensetwin.sensors.audio.pbr_engine.physics import lugre_warp_setup
from sensetwin.sensors.audio.pbr_engine.physics import lugre_warp_resonators

from test_lugre_warp import (
    AUDIO_RTOL, AUDIO_ATOL, ENERGY_RTOL, ENERGY_ATOL, PARAMS,
    SCALAR_RTOL, SCALAR_ATOL, STATE_RTOL, STATE_ATOL, _assert_parity,
    _gpu, _host, _tracks, cuda_runtime, oracle,
)

REGRESSION_PARAMS = {
    "k_static": 0.3712062544472768,
    "k_dynamic": 0.15958396369026728,
    "stribeck_vel": 1.735696518996385,
    "break_away": 0.47772640484806805,
    "bristle_stiffness": 2.1176098157266843,
    "bristle_dissipation": 168.6253965750212,
    "viscosity": 0.3293289589659966,
    "noisiness": 0.0,
}


@wp.kernel(module="unique")
def _initialize_layout(
    modes: wp.array(dtype=wp.float64, ndim=2),
    params: wp.array(dtype=wp.float64, ndim=1),
    coefficients: wp.array(dtype=wp.float64, ndim=2),
):
    lugre_warp_setup.initialize_coefficients(modes, coefficients, params)


@wp.kernel(module="unique")
def _dsp_layout(
    state: wp.array(dtype=wp.float64, ndim=2),
    coefficients: wp.array(dtype=wp.float64, ndim=2),
):
    lugre_warp_resonators.dsp_body(state, coefficients)


def _mode_rows(count):
    base = np.array([[110.946507, 0.00325670674, 0.000705321131,
                      1.08853878e-6]])
    rows = [base * (1.0 + 0.37 * index) for index in range(count)]
    return np.concatenate(rows)


def _device(torch, value):
    return wp.from_torch(torch.as_tensor(value, dtype=torch.float64,
                                        device="cuda"), dtype=wp.float64)


def _expected_coefficients(modes, rate):
    dt = 1.0 / rate
    rows = np.empty((len(modes) + 1, 11))
    rows[0] = (1.0, 0.0, dt * dt, -2.0, 1.0, 1.0 / dt, -1.0 / dt, 1.0,
               0.0, 0.0, 0.0)
    high, low = 0.42 * rate, min(45.0, 0.21 * rate)
    g = np.tan(np.pi * np.clip(185.0, low, high) / rate)
    a1 = 1.0 / (1.0 + g * (g + 1.0 / 0.707))
    rows[0, 8:] = a1, g * a1, g * g * a1
    for index, (hz, rt60, mass, gain) in enumerate(modes, start=1):
        hz = np.clip(hz, 30.0, 0.44 * rate)
        mass = max(mass, 5.0e-4)
        rt60 = max(rt60, 2.0e-4)
        gain = max(gain, 1.0e-9)
        omega = 2.0 * np.pi * hz
        damping = 2.0 / (2.0 * rt60 / np.log(1000.0))
        radius = np.exp(-damping * dt)
        sinc = np.sin(omega * dt) / (omega * dt)
        rows[index, :8] = (
            mass, omega * omega * mass, radius * sinc * dt * dt / mass,
            -2.0 * radius * np.cos(omega * dt), radius * radius,
            np.cos(omega * dt) / (sinc * dt) - damping, -radius / (sinc * dt),
            gain,
        )
    return rows


@pytest.mark.parametrize("count", [1, 2, 5])
def test_guide_and_body_coefficient_layout(cuda_runtime, count):
    torch, warp = cuda_runtime
    modes = _mode_rows(count)
    rate = 48000.0
    device_modes = _device(torch, modes)
    params = _device(torch, [rate, 0.0])
    coefficient_storage = torch.full((count + 2, 11), float("nan"),
                                      dtype=torch.float64, device="cuda")
    state_storage = torch.zeros((count + 2, 4), dtype=torch.float64,
                                device="cuda")
    state_storage[0] = float("nan")
    state_storage[-1] = 12345.0
    coefficients = wp.from_torch(coefficient_storage[:-1], dtype=wp.float64)
    state = wp.from_torch(state_storage[:-1], dtype=wp.float64)
    with wp.ScopedStream(warp.stream_from_torch(torch.cuda.current_stream()),
                         sync_enter=False, sync_exit=False):
        wp.launch(_initialize_layout, dim=1, inputs=[device_modes, params,
                                                    coefficients])
        wp.launch(_dsp_layout, dim=1, inputs=[state, coefficients])
    actual = wp.to_torch(coefficients).cpu().numpy()
    np.testing.assert_allclose(actual[:, :8], _expected_coefficients(
        modes, rate)[:, :8], rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(actual[0, 8:], _expected_coefficients(
        modes, rate)[0, 8:], rtol=2e-14, atol=2e-14)
    np.testing.assert_array_equal(actual[0, :5],
                                  [1.0, 0.0, 1.0 / rate**2, -2.0, 1.0])
    resonators = wp.to_torch(state).cpu().numpy()
    assert np.isnan(resonators[0]).all()
    assert np.isfinite(resonators[1:]).all()
    assert np.count_nonzero(np.isfinite(resonators)) == 4 * count
    np.testing.assert_array_equal(state_storage[-1].cpu().numpy(),
                                  np.full(4, 12345.0))


def test_auditor_one_frame_matches_compiled_sdt(cuda_runtime, oracle):
    torch, _ = cuda_runtime
    modes = np.array([
        [110.946507, 0.00325670674, 0.000705321131, 1.08853878e-6],
    ])
    slip, normal = np.array([0.2]), np.array([20.0])
    params = np.array(list(REGRESSION_PARAMS.values()))
    expected = oracle(slip, normal, modes, params, 48000.0)
    actual = _host(_gpu(torch, slip, normal, modes, REGRESSION_PARAMS))
    _assert_parity(expected, actual)


@pytest.mark.parametrize("count", [1, 2, 5])
def test_multiple_mode_counts_match_compiled_sdt(cuda_runtime, oracle, count):
    torch, _ = cuda_runtime
    modes = _mode_rows(count)
    slip, normal = _tracks("stribeck", 257)
    expected = oracle(slip, normal, modes, np.array(list(PARAMS.values())),
                      48000.0)
    _assert_parity(expected, _host(_gpu(torch, slip, normal, modes)))


@pytest.mark.parametrize("count", [1, 2, 5])
def test_multimode_chunk_continuity(cuda_runtime, oracle, count):
    torch, _ = cuda_runtime
    modes = _mode_rows(count)
    slip, normal = _tracks("separation", 512)
    split = 193
    expected = oracle(slip, normal, modes, np.array(list(PARAMS.values())),
                      48000.0)
    actual = _host(_gpu(torch, slip, normal, modes))
    _assert_parity(expected, actual)
    state, chunks = None, []
    for start, stop in ((0, split), (split, len(slip))):
        result = _gpu(torch, slip[start:stop], normal[start:stop], modes,
                      initial=state)
        audio, resonators, scalars = _host(result)
        chunks.append(audio)
        state = lugre_warp.LugreState(result.state.resonators,
                                      result.state.scalars)
    np.testing.assert_allclose(np.concatenate(chunks), expected[0],
                               rtol=AUDIO_RTOL, atol=AUDIO_ATOL)
    np.testing.assert_allclose(state.resonators.cpu().numpy(), expected[1],
                               rtol=STATE_RTOL, atol=STATE_ATOL)
    for index in (0, 2, 3, 4):
        np.testing.assert_allclose(state.scalars.cpu().numpy()[index],
                                   expected[2][index], rtol=SCALAR_RTOL,
                                   atol=SCALAR_ATOL)
    np.testing.assert_allclose(state.scalars.cpu().numpy()[1], expected[2][1],
                               rtol=ENERGY_RTOL, atol=ENERGY_ATOL)
