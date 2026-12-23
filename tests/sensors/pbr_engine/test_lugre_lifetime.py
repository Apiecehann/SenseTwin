"""Asynchronous lifetime and validation regressions for the LuGre primitive."""
from __future__ import annotations

import gc
import subprocess
import sys
import weakref

import numpy as np
import pytest
import warp as wp

from sensetwin.sensors.audio.pbr_engine.physics import lugre_warp

from test_lugre_warp import (
    MODES, PARAMS, _forbid_transfer, _tracks, cuda_runtime,
)

_ASYNC_CHECK = """
import numpy as np
import os
import sys
import torch
import warp as wp
from sensetwin.sensors.audio.pbr_engine.physics import lugre_warp
modes = np.array([[300.0, 0.2, 1.0, 1.0]])
silent = sys.argv[1] == 'silent'
if silent:
    modes[0, 3] = np.nan
else:
    modes[0, 0] = 0.0
if sys.argv[1] == 'unresolved':
    modes[0, 0] = 1.e20
if sys.argv[1] == 'overflow':
    modes[0, 0] = 300.0

arrays = [torch.as_tensor(value, dtype=torch.float64, device='cuda')
          for value in (np.full(8, 0.2), np.full(8, 2.0), modes)]
params = dict(k_static=0.8, k_dynamic=0.4, stribeck_vel=0.1,
              break_away=0.2, bristle_stiffness=1000.0,
              bristle_dissipation=10.0, viscosity=1.0, noisiness=0.0)
if sys.argv[1] == 'overflow':
    arrays[0].fill_(1.e308)
    arrays[1].fill_(1.e308)
if silent:
    params.update(k_static=0.0, k_dynamic=0.0)
sync = torch.cuda.synchronize
def forbidden(*args, **kwargs):
    raise AssertionError('synchronous validation or transfer')
torch.cuda.synchronize = forbidden
wp.synchronize = forbidden
wp.synchronize_stream = forbidden
wp.synchronize_device = forbidden
result = lugre_warp.lugre_voice_device(*arrays, params, 48000.0)
assert result.audio.shape == (8,)
print('RETURNED_BEFORE_SYNC')
torch.cuda.synchronize = sync
try:
    sync()
except RuntimeError as error:
    assert 'device-side assert' in str(error)
    print('EXPECTED_ASYNC_ERROR', flush=True)
    os._exit(0)
else:
    raise AssertionError('invalid tensor did not fail at synchronization')
"""


def test_state_outputs_retain_launch_buffers(cuda_runtime, monkeypatch):
    torch, warp = cuda_runtime
    base = np.linspace(-0.2, 0.4, 128)
    slip = base[::2]
    normal = np.full(len(slip), 2.0)
    modes = MODES.copy()
    arrays = [torch.as_tensor(value, dtype=torch.float64, device="cuda")
              for value in (slip, normal, modes)]
    initial = lugre_warp.LugreState(
        torch.zeros((len(modes) + 1, 4), dtype=torch.float64, device="cuda"),
        torch.zeros(5, dtype=torch.float64, device="cuda"))
    with _forbid_transfer(monkeypatch, torch, warp):
        result = lugre_warp.lugre_voice_device(*arrays, PARAMS, 48000.0,
                                               initial)
    state = result.state
    retained = state.resonators._lugre_keepalive
    references = [weakref.ref(value) for value in retained]
    del result, arrays, initial
    for _ in range(16):
        torch.empty((4 * 1024 * 1024,), dtype=torch.float64, device="cuda")
    gc.collect()
    assert all(reference() is not None for reference in references)
    for output in (state.resonators, state.scalars):
        keepalive = output._lugre_keepalive
        assert keepalive[1].is_cuda and keepalive[2].is_cuda
        assert keepalive[1].dtype == torch.float64
        assert keepalive[2].shape == (len(modes) + 1, 11)
        assert keepalive[0].device.type == "cpu"
    torch.cuda.synchronize()
    assert torch.isfinite(state.resonators).all()
    assert torch.isfinite(state.scalars).all()


@pytest.mark.parametrize(
    "voice", ["active", "silent", "overflow", "unresolved"])
def test_tensor_validation_fails_at_synchronization(cuda_runtime, voice):
    result = subprocess.run(
        [sys.executable, "-c", _ASYNC_CHECK, voice], capture_output=True,
        text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    assert "RETURNED_BEFORE_SYNC" in result.stdout
    assert "EXPECTED_ASYNC_ERROR" in result.stdout


def test_frictionless_checkpoint_is_preserved(cuda_runtime):
    torch, _ = cuda_runtime
    values = np.arange((len(MODES) + 1) * 4, dtype=np.float64) / 17.0
    initial = lugre_warp.LugreState(
        torch.as_tensor(values.reshape(len(MODES) + 1, 4), dtype=torch.float64,
                        device="cuda"),
        torch.as_tensor(np.arange(5, dtype=np.float64), dtype=torch.float64,
                        device="cuda"))
    expected_state = initial.resonators.cpu().numpy().copy()
    expected_scalars = initial.scalars.cpu().numpy().copy()
    slip, normal = _tracks("stick_slip", 64)
    arrays = [torch.as_tensor(value, dtype=torch.float64, device="cuda")
              for value in (slip, normal)]
    result = lugre_warp.lugre_voice_device(*arrays, torch.as_tensor(
        MODES, dtype=torch.float64, device="cuda"),
        dict(PARAMS, k_static=0.0, k_dynamic=0.0), 48000.0, initial)
    assert torch.count_nonzero(result.audio) == 0
    np.testing.assert_array_equal(result.state.resonators.cpu().numpy(),
                                  expected_state)
    np.testing.assert_array_equal(result.state.scalars.cpu().numpy(),
                                  expected_scalars)
