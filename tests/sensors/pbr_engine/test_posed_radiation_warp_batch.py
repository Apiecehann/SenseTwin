"""Posed component projections share one packed Warp listener batch."""
from __future__ import annotations

import numpy as np
import pytest

from test_posed_radiation import _QZ90, _RECEIVER, _pose, _source
from sensetwin.sensors.audio.pbr_engine.physics import radiation_warp
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch, warp


def test_component_tracks_pack_tasks_and_match_cpu(cuda_runtime, monkeypatch):
    first = _source(blocks=(np.eye(2),), amplitudes=(np.zeros(2),))
    second = _source(blocks=(2.0 * np.eye(2),), amplitudes=(np.zeros(2),))
    base = _source(
        apertures=(first.apertures[0], second.apertures[0]),
        blocks=(first.blocks[0], second.blocks[0]),
        amplitudes=(np.zeros(2), np.zeros(2)))
    count = 8
    times = np.arange(count) / 1000.0
    first_pose = np.tile(_pose((0.01, 0.0, 0.0), _QZ90), (count, 1))
    second_pose = np.tile(_pose((0.0, 0.02, 0.0)), (count, 1))
    source = PosedRadiationSource(base, (first_pose, second_pose))
    receivers = np.broadcast_to(_RECEIVER, (count, 3)).copy()
    receivers[:, 0] += times

    def receiver_at(values):
        values = np.asarray(values)
        return np.column_stack((
            _RECEIVER[0] + values, np.full_like(values, _RECEIVER[1]),
            np.full_like(values, _RECEIVER[2])))

    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    expected = source.gain_track(receivers, receiver_at, 1000.0)
    batch_sizes = []
    original = radiation_warp._gpu_accumulate_batch

    def capture(_runtime, tasks):
        batch_sizes.append(len(tasks))
        return original(_runtime, tasks)

    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 0)
    monkeypatch.setattr(radiation_warp, "_gpu_accumulate_batch", capture)
    actual = source.gain_track(receivers, receiver_at, 1000.0)
    assert batch_sizes == [2]
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
