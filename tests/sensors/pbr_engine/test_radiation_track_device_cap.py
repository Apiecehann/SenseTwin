"""Conservative device-chunk cap sizing and compact projection parity."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from test_radiation_track_device import (
    _FREQUENCIES, _problem, cuda_runtime,
)
from test_moving_geometry_warp import numpy_moving_geometry
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_track, radiation_track_effective,
    radiation_geometry_device as geometry_device,
    radiation_track_device as track_device,
)


def test_device_chunk_cap_limits_initial_block():
    local = (np.zeros((4096, 3)), np.zeros((1, 3)), np.zeros(1),
             np.zeros((1, 7)), None)
    surface = SimpleNamespace(points=np.zeros((4096, 3)))
    modes = np.zeros((2, 4096))
    frequencies = np.array([180.0, 720.0])
    samples = 48000
    limit = track_device._node_limit(
        local, surface, modes, frequencies, samples)
    assert 0 < limit < len(surface.points)
    assert track_device._estimate(
        local, limit, surface, modes, frequencies, samples
    ).device <= track_device._MAX_DEVICE_CHUNK_BYTES
    assert track_device._estimate(
        local, limit * 2, surface, modes, frequencies, samples
    ).device > track_device._MAX_DEVICE_CHUNK_BYTES


def test_capped_device_chunks_preserve_parity(cuda_runtime, monkeypatch):
    aperture, receivers, receiver_at, geometry, effective_modes = _problem()
    surface = radiation_track._surfaces(aperture, _FREQUENCIES)[0]
    with monkeypatch.context() as patch:
        patch.setattr(track_device, "project_moving_surface",
                      lambda *args, **kwargs: None)
        patch.setattr(radiation_track_effective, "project_effective",
                      lambda *args, **kwargs: None)
        with numpy_moving_geometry():
            expected = radiation_track._project_surface(
                surface, _FREQUENCIES, receivers, receiver_at, 1000.0,
                len(receivers), geometry, effective_modes)
    monkeypatch.setattr(track_device, "_MAX_DEVICE_CHUNK_BYTES", 8000)
    calls = []
    original = geometry_device.project_moving_device

    def project(*args, **kwargs):
        calls.append(len(args[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(geometry_device, "project_moving_device", project)
    actual = radiation_track._project_surface(
        surface, _FREQUENCIES, receivers, receiver_at, 1000.0, len(receivers),
        geometry, effective_modes)
    assert calls and max(calls) < len(surface.points)
    assert sum(calls) == len(surface.points)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
