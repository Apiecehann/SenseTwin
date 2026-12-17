"""CUDA absence and dependency failures must not select CPU numerics."""
from __future__ import annotations

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    posed_pose_warp, radiation_geometry_warp, radiation_warp,
)


def _contraction():
    distances = np.ones((4, 8))
    frequencies = np.array([200.0, 400.0])
    weights = np.ones(8)
    modes = np.ones((2, 8), dtype=complex)
    return distances, frequencies, weights, modes, np.zeros((2, 4), complex)


def _pose_inputs():
    track = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (3, 1))
    track[:, 0] = np.arange(3) * 0.01
    return track, np.linspace(0.0, 2.0, 32), 1000.0


def _geometry_inputs():
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    receivers = np.tile([0.0, 1.0, 0.0], (4, 1))
    times = np.arange(4) / 1000.0
    return points, receivers, times, lambda values: receivers.copy(), 1000.0


def _forbid_cpu(monkeypatch, module, name):
    monkeypatch.setattr(
        module, name, lambda *args: pytest.fail("CUDA failure used CPU"))


@pytest.mark.parametrize("failure", ["unavailable", "oserror"])
def test_contraction_cuda_failure_never_uses_numpy(monkeypatch, failure):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(radiation_warp, "_RUNTIME", None)
    if failure == "unavailable":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    else:
        def broken():
            raise OSError("CUDA driver library could not be loaded")

        monkeypatch.setattr(radiation_warp, "_import_runtime", broken)
    _forbid_cpu(monkeypatch, radiation_warp, "_numpy_accumulate")
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        radiation_warp.accumulate_nodes(
            *_contraction()[:4], _contraction()[4], min_elements=0)
    assert "reason=" in str(error.value)


@pytest.mark.parametrize("failure", ["unavailable", "oserror"])
def test_pose_cuda_failure_never_uses_cpu(monkeypatch, failure):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(posed_pose_warp, "_RUNTIME", None)
    if failure == "unavailable":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    else:
        def broken():
            raise OSError("CUDA driver library could not be loaded")

        monkeypatch.setattr(posed_pose_warp, "_import_runtime", broken)
    _forbid_cpu(monkeypatch, posed_pose_warp, "_cpu_pose_at")
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        posed_pose_warp.pose_at(*_pose_inputs(), min_elements=0)
    assert "reason=" in str(error.value)


@pytest.mark.parametrize("failure", ["unavailable", "oserror"])
def test_static_geometry_cuda_failure_never_uses_cpu(monkeypatch, failure):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(radiation_warp, "_RUNTIME", None)
    if failure == "unavailable":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    else:
        def broken():
            raise OSError("CUDA driver library could not be loaded")

        monkeypatch.setattr(radiation_warp, "_import_runtime", broken)
    _forbid_cpu(monkeypatch, radiation_geometry_warp, "cpu_static_distance")
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        radiation_geometry_warp.static_distance(
            *_geometry_inputs(), min_elements=0)
    assert "reason=" in str(error.value)


def test_explicit_numpy_contraction_remains_available_without_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        radiation_warp, "_load_runtime",
        lambda: pytest.fail("explicit NumPy loaded CUDA"))
    values = _contraction()
    radiation_warp.accumulate_nodes(
        *values[:4], values[4], min_elements=0, backend="numpy")
    assert np.all(np.isfinite(values[4]))
