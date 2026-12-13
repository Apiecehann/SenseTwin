"""CPU-authoritative parity checks for the opt-in FP32 radiation experiment."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from benchmark_moving_geometry_warp import _problem
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_component_device as component,
    radiation_fp32_experiment as fp32,
    radiation_geometry_device as geometry,
    radiation_geometry_warp as cpu_geometry,
    radiation_track,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_surfaces import (
    _Surface,
)


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch


def _case():
    problem = _problem(4, 320, 16)
    rng = np.random.default_rng(81)
    weights = rng.uniform(0.01, 0.1, 16)
    modes = rng.normal(size=(2, 16)) + 1j * rng.normal(size=(2, 16))
    surface = _Surface(problem["points"], weights, modes)
    block = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    scale = np.array([0.3, 1.7])
    args = (problem["points"], problem["receivers"], problem["times"],
            problem["receiver_at"], 48000.0, problem["geometry"])
    return problem, surface, block, scale, args


def _interpolate(values, mode, source):
    if source < 0.0:
        return 0.0
    lower = int(np.floor(source))
    fraction = source - lower
    right = min(lower + 1, values.shape[1] - 1)
    return values[mode, lower] + fraction * (
        values[mode, right] - values[mode, lower])


def _cpu_readout(gain, delay, velocity, accel):
    out = np.zeros(velocity.shape[1])
    for sample in range(len(out)):
        for mode in range(len(gain)):
            source = sample - delay[mode, sample]
            motion = _interpolate(velocity, mode, source)
            motion_accel = _interpolate(accel, mode, source)
            out[sample] += gain[mode, sample].real * motion
            out[sample] += gain[mode, sample].imag * motion_accel
    return out


def test_fp32_chain_matches_cpu_reference(cuda_runtime):
    torch = cuda_runtime
    problem, surface, block, scale, args = _case()
    expected_distance = cpu_geometry.cpu_tracked_distance(*args)
    handle = fp32.moving_distance_fp32(*args)
    handle.validate()
    distance = handle.distances.cpu().numpy()
    np.testing.assert_allclose(distance, expected_distance,
                               rtol=2.0e-6, atol=1.0e-6)
    full = radiation_track._project_surface(
        surface, problem["hz"], problem["receivers"],
        problem["receiver_at"], 48000.0, len(problem["times"]),
        track_geometry=problem["geometry"])
    expected_gain = np.einsum("ftm,fm->mt", full, block) * scale[:, None]
    actual = fp32.component_gain_fp32(
        surface, problem["hz"], block, scale, handle, 48000.0)
    real, imag, delay = (value.cpu().numpy() for value in actual)
    gain = real + 1j * imag
    relative_l2 = np.linalg.norm(gain - expected_gain) / np.linalg.norm(
        expected_gain)
    assert relative_l2 < 5.0e-5
    expected_delay = np.average(expected_distance, axis=0,
                                weights=np.abs(surface.weights))
    expected_delay = expected_delay * 48000.0 / C_AIR
    np.testing.assert_allclose(delay, np.broadcast_to(expected_delay,
                                                      delay.shape),
                               rtol=2.0e-6, atol=1.0e-4)
    rng = np.random.default_rng(19)
    velocity = rng.normal(scale=0.1, size=(2, 320))
    accel = rng.normal(scale=2.0, size=(2, 320))
    expected_delay = np.broadcast_to(expected_delay, (2, 320))
    expected = _cpu_readout(expected_gain, expected_delay, velocity, accel)
    assert np.any(expected)
    motion = tuple(torch.tensor(value, dtype=torch.float32, device="cuda")
                   for value in (velocity, accel))
    output = fp32.fused_readout_fp32(
        actual[:2], *motion, actual[2]).cpu().numpy()
    assert np.linalg.norm(output - expected) / np.linalg.norm(expected) < 1e-4


def test_fp32_readout_preserves_impulse_support_for_representative_delay(
        cuda_runtime):
    torch = cuda_runtime
    real = torch.ones((1, 1), dtype=torch.float32, device="cuda")
    imag = torch.zeros_like(real)
    delay = torch.full((1, 1), 2.5, dtype=torch.float32, device="cuda")
    motion = torch.zeros((1, 8), dtype=torch.float32, device="cuda")
    motion[0, 0] = 1.0
    out = fp32.fused_readout_fp32((real, imag), motion, motion, delay)
    values = out.cpu().numpy()
    assert np.flatnonzero(values).tolist() == [3]
    assert values[3] == 0.5


def test_fp32_zero_delay_is_rejected(cuda_runtime):
    code = """
import torch
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_fp32_experiment as fp32,
)
motion = torch.zeros((1, 4), dtype=torch.float32, device='cuda')
motion[0, 0] = 1.0
real = torch.ones((1, 1), dtype=torch.float32, device='cuda')
imag = torch.zeros_like(real)
delay = torch.tensor([[1.0e-50]], dtype=torch.float32, device='cuda')
fp32.fused_readout_fp32((real, imag), motion, motion, delay)
try:
    torch.cuda.synchronize()
except Exception as error:
    assert 'device-side assert' in str(error)
else:
    raise AssertionError('FP32 zero-delay underflow was accepted')
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr


def test_existing_fp64_chain_remains_fp64(cuda_runtime):
    problem, surface, block, scale, args = _case()
    handle = geometry.moving_distance_device(*args)
    gain = component.component_gain_device(
        surface, problem["hz"], block, scale, handle, 48000.0)
    assert handle.distances.dtype == cuda_runtime.float64
    assert all(value.dtype == cuda_runtime.float64 for value in gain)
