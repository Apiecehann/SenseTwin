"""Warp finite-value failures surface at the explicit host boundary."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    modal_forced_warp as forced,
)
from test_modal_forced_warp import _cuda, _inputs


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch


@pytest.mark.parametrize("index", [0, 1, 2, 3],
                         ids=["coefficients", "forcing", "initial_q",
                              "initial_v"])
def test_nonfinite_inputs_reject_at_to_host(cuda_runtime, index):
    torch = cuda_runtime
    values = list(_inputs())
    values[index].flat[0] = np.nan
    out = forced.forced_channels_device(*_cuda(torch, values))
    with pytest.raises(
            ValueError, match="forced modal inputs must be finite"):
        forced.to_host(out)


def test_nonfinite_output_rejects_at_to_host(cuda_runtime):
    torch = cuda_runtime
    values = list(_inputs())
    values[0][0, 0] = 1.0e308
    values[1][0, 0] = 1.0e308
    out = forced.forced_channels_device(*_cuda(torch, values))
    with pytest.raises(
            ValueError, match="forced modal channels must be finite"):
        forced.to_host(out)
