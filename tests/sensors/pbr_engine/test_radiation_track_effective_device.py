"""Moving wrapper effective-row slicing and device activation parity."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest

from test_radiation_track_device import (
    _FREQUENCIES, _problem, _reference, cuda_runtime, native_batch,
)
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_geometry_device as geometry_device,
    radiation_moving_geometry_warp, radiation_track,
)
from sensetwin.sensors.audio.pbr_engine.physics.aperture_pose import (
    PosedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.boundary_aperture import (
    BoundaryAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.drive_calibration import (
    GroupedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.frame3d_aperture import (
    FrameAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.plate_rigid import (
    _Coordinates,
)


def _wrapper(kind, aperture):
    if kind == "boundary":
        return BoundaryAperture(aperture, aperture), 4
    if kind == "coordinates":
        return _Coordinates([aperture], aperture), 4
    if kind == "grouped":
        return GroupedAperture([([1, 0], aperture)], 3), 3
    if kind == "frame":
        frame = object.__new__(FrameAperture)
        frame.surface = aperture
        frame.inverse = np.array([[1.0, 0.2], [0.3, 0.8]])
        return frame, 2
    posed = PosedAperture(
        BoundaryAperture(aperture, aperture), np.eye(3),
        np.array([.03, -.02, .01]), np.array([.3, .2, .5]), _FREQUENCIES)
    return posed, 4


@pytest.mark.parametrize("backend", ["cpu", "native"])
@pytest.mark.parametrize("kind", [
    "boundary", "coordinates", "grouped", "frame", "posed_boundary",
])
def test_wrapper_effective_rows_match_legacy_full_contraction(
        cuda_runtime, native_batch, monkeypatch, kind, backend):
    aperture, receivers, receiver_at, geometry, _modes = _problem()
    aperture, columns = _wrapper(kind, aperture)
    rng = np.random.default_rng(919)
    modes = (rng.normal(size=(2, columns))
             + 1j * rng.normal(size=(2, columns)))
    batch = native_batch if backend == "native" else None
    expected = _reference(
        monkeypatch, aperture, receivers, receiver_at, geometry, modes, batch)
    calls = []
    original = geometry_device.project_moving_device

    def project(*args, **kwargs):
        calls.append(len(args[0]))
        return original(*args, **kwargs)

    monkeypatch.setattr(geometry_device, "project_moving_device", project)
    scope = (nullcontext() if batch is None else
             radiation_moving_geometry_warp.native_batch_scope(batch))
    with scope:
        actual = radiation_track.project_aperture_track(
            aperture, _FREQUENCIES, receivers, receiver_at, 1000.0,
            track_geometry=geometry, effective_modes=modes)
    assert calls
    assert actual.shape == (2, len(receivers))
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
