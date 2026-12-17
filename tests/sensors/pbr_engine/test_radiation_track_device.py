"""Moving effective-mode gain fast-path parity and guarded fallbacks."""
from __future__ import annotations

import ctypes
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import PI
from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_budget,
    radiation_device, radiation_geometry_device as geometry_device,
    radiation_moving_geometry_warp,
    radiation_track_effective,
    radiation_track, radiation_track_device as track_device,
)
from sensetwin.sensors.audio.pbr_engine.physics.aperture_pose import (
    PosedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.boundary_aperture import (
    BoundaryAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    CircularPlateAperture, PlateAperture, SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from test_moving_geometry_warp import numpy_moving_geometry

_FREQUENCIES = np.array([180.0, 720.0])
_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def cuda_runtime():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    warp = pytest.importorskip("warp")
    if warp.get_cuda_device_count() < 1:
        pytest.skip("Warp has no CUDA device")
    return torch


@pytest.fixture(scope="module")
def native_batch():
    path = _ROOT / "build/native/Release/pbr_principled.dll"
    if not path.is_file():
        pytest.skip("native PBR library is unavailable")
    return NativeBatch(ctypes.CDLL(str(path)))


def _aperture(kind):
    sides = ((0.0, 1.0), (-0.006, -0.8))
    if kind == "plate":
        return PlateAperture(
            (0.24, 0.16), [(1, 1, 180.0, 0.4), (1, 2, 720.0, 0.7)],
            lambda points, m, n: np.cos(PI * points[:, 0] / 0.24)
            * np.cos(m * n * PI * points[:, 1] / 0.16), sides=sides,
            position=(0.1, 0.0, 0.2))
    if kind == "circular":
        return CircularPlateAperture(
            0.12, [(180.0, 0.4), (720.0, 0.7)],
            lambda index, ratio: (index + 1) * ratio, sides=sides)
    points = np.array([[0., 0., 0.], [.1, 0., 0.],
                       [0., .08, 0.], [.04, .03, .01]])
    return SurfaceAperture(
        points, np.array([.1, .2, .3, .4]),
        [(180.0, 0.4), (720.0, 0.7)],
        lambda index, values: np.cos((index + 1) * values[:, 0]),
        sides=sides)


def _problem(kind="surface"):
    count = 26
    index = np.arange(count)
    x = 0.006 * index + 0.03 * (index >= 14)
    angles = 0.002 * np.sin(index)
    quaternions = np.column_stack((np.sin(angles / 2), np.zeros(count),
                                   np.zeros(count), np.cos(angles / 2)))
    poses = np.column_stack((x, np.zeros(count), np.zeros(count), quaternions))
    receivers = np.column_stack((0.32 + 0.015 * index,
                                 np.full(count, 0.2), np.full(count, 0.5)))
    times = np.arange(count) / 1000.0

    def receiver_at(values):
        return np.column_stack((
            np.interp(values, times, receivers[:, 0]),
            np.interp(values, times, receivers[:, 1]),
            np.interp(values, times, receivers[:, 2])))

    clipped = times[4:22]
    geometry = _TrackGeometry(
        pose_track(poses[4:22]), clipped, receiver_at(clipped), 1000.0)
    aperture = _aperture(kind)
    modes = np.array([[1. + .2j, .3j], [-.2, .8 - .1j]])
    return aperture, receivers[4:22], receiver_at, geometry, modes


def _reference(monkeypatch, aperture, receivers, receiver_at, geometry, modes,
               batch=None):
    with monkeypatch.context() as patch:
        patch.setattr(track_device, "project_moving_surface",
                      lambda *args, **kwargs: None)
        patch.setattr(radiation_track_effective, "project_effective",
                      lambda *args, **kwargs: None)
        scope = (nullcontext() if batch is None else
                 radiation_moving_geometry_warp.native_batch_scope(batch))
        with scope, numpy_moving_geometry():
            return radiation_track.project_aperture_track(
                aperture, _FREQUENCIES, receivers, receiver_at, 1000.0,
                track_geometry=geometry, effective_modes=modes)


@pytest.mark.parametrize("backend", ["cpu", "native"])
@pytest.mark.parametrize("kind,wrapper", [
    ("plate", None), ("circular", None), ("surface", None),
    ("surface", "posed"), ("plate", "boundary"),
])
def test_moving_parity_with_clipped_seam_spans(
        cuda_runtime, monkeypatch, native_batch, kind, wrapper, backend):
    aperture, receivers, receiver_at, geometry, modes = _problem(kind)
    if wrapper == "posed":
        aperture = PosedAperture(
            aperture, np.eye(3), np.array([.03, -.02, .01]),
            np.array([.3, .2, .5]), _FREQUENCIES)
        geometry = aperture.track_geometry(geometry)
    if wrapper == "boundary":
        aperture = BoundaryAperture(aperture, aperture)
        modes = None
    batch = native_batch if backend == "native" else None
    expected = _reference(
        monkeypatch, aperture, receivers, receiver_at, geometry, modes, batch)
    calls = []
    original = geometry_device.project_moving_device

    def project(*args, **kwargs):
        calls.append((len(args[0]), kwargs["full_modes"]))
        return original(*args, **kwargs)

    def forbidden_distance(*args, **kwargs):
        pytest.fail("device fast path transferred host distances")

    monkeypatch.setattr(geometry_device, "project_moving_device", project)
    monkeypatch.setattr(geometry_device.DeviceDistance, "to_host",
                        forbidden_distance)
    scope = (nullcontext() if batch is None else
             radiation_moving_geometry_warp.native_batch_scope(batch))
    reference_scope = (nullcontext() if batch is not None
                       else numpy_moving_geometry())
    with scope, reference_scope:
        actual = radiation_track.project_aperture_track(
            aperture, _FREQUENCIES, receivers, receiver_at, 1000.0,
            track_geometry=geometry, effective_modes=modes)
    if wrapper in (None, "posed"):
        assert calls and all(full is False for _, full in calls)
    else:
        assert not calls
    assert actual.shape == expected.shape
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


def test_chunk_accumulator_has_one_host_copy_and_preserves_scale(
        cuda_runtime, monkeypatch):
    aperture, receivers, receiver_at, geometry, modes = _problem()
    posed = PosedAperture(
        aperture, np.eye(3), np.array([.03, -.02, .01]),
        np.array([.3, .2, .5]), _FREQUENCIES)
    geometry = posed.track_geometry(geometry)
    surface = radiation_track._surfaces(aperture, _FREQUENCIES)[0]
    surface.prefactor = 0.75 - 0.4j
    with monkeypatch.context() as patch:
        patch.setattr(track_device, "project_moving_surface",
                      lambda *args, **kwargs: None)
        with numpy_moving_geometry():
            expected = radiation_track._project_surface(
                surface, _FREQUENCIES, receivers, receiver_at, 1000.0,
                len(receivers), geometry, modes)
    monkeypatch.setattr(track_device, "_node_limit", lambda *args: 3)
    copies = []
    original = radiation_device.DeviceGainTrack.to_host

    def copy(track):
        copies.append(track.shape)
        return original(track)

    monkeypatch.setattr(radiation_device.DeviceGainTrack, "to_host", copy)
    monkeypatch.setattr(
        geometry_device.DeviceDistance, "to_host",
        lambda *_args: pytest.fail("distance host transfer"))
    actual = radiation_track._project_surface(
        surface, _FREQUENCIES, receivers, receiver_at, 1000.0, len(receivers),
        geometry, modes)
    assert copies == [(2, 18)]
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


def test_missing_cuda_is_diagnostic_before_device_call(monkeypatch):
    aperture, receivers, receiver_at, geometry, modes = _problem()
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(radiation_device, "_RUNTIME", None)
    monkeypatch.setattr(
        geometry_device, "project_moving_device",
        lambda *args, **kwargs: pytest.fail("device called without CUDA"))
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        radiation_track.project_aperture_track(
            aperture, _FREQUENCIES, receivers, receiver_at, 1000.0,
            track_geometry=geometry, effective_modes=modes)
    assert "requires CUDA" in str(error.value)


def test_budget_failure_is_diagnostic_before_device_call(monkeypatch):
    aperture, receivers, receiver_at, geometry, modes = _problem()
    monkeypatch.setattr(radiation_budget, "_DEVICE_BYTES", 1)
    monkeypatch.setattr(
        geometry_device, "project_moving_device",
        lambda *args, **kwargs: pytest.fail("device called over budget"))
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        radiation_track.project_aperture_track(
            aperture, _FREQUENCIES, receivers, receiver_at, 1000.0,
            track_geometry=geometry, effective_modes=modes)
    assert "budget=" in str(error.value)


def test_device_budget_counts_frequencies_instead_of_their_values():
    local = (np.zeros((2, 3)), np.zeros((4, 3)), np.zeros(4),
             np.zeros((5, 7)), None)
    low = track_device._device_bytes(local, 8, np.array([1.0, 2.0]), 4)
    high = track_device._device_bytes(
        local, 8, np.array([180.0, 720.0]), 4)
    assert low == high
    assert low == track_device._device_bytes(
        local, 8, np.array([180.0, 720.0, 1500.0]), 4) - (
            track_device._device_bytes(
                local, 8, np.array([180.0, 720.0]), 4)
            - track_device._device_bytes(
                local, 8, np.array([180.0]), 4))


def test_capability_error_is_diagnostic_but_arbitrary_error_propagates(
        monkeypatch):
    aperture, receivers, receiver_at, geometry, modes = _problem()
    def fail(*args, **kwargs):
        raise RuntimeError("no kernel image is available")

    monkeypatch.setattr(geometry_device, "project_moving_device", fail)
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        radiation_track.project_aperture_track(
            aperture, _FREQUENCIES, receivers, receiver_at, 1000.0,
            track_geometry=geometry, effective_modes=modes)
    assert "no kernel image" in str(error.value)

    def unexpected(*args, **kwargs):
        raise RuntimeError("unexpected projection failure")

    monkeypatch.setattr(geometry_device, "project_moving_device", unexpected)
    with pytest.raises(RuntimeError, match="unexpected projection failure"):
        radiation_track.project_aperture_track(
            aperture, _FREQUENCIES, receivers, receiver_at, 1000.0,
            track_geometry=geometry, effective_modes=modes)


def test_static_and_no_effective_paths_do_not_call_device(monkeypatch):
    aperture, receivers, receiver_at, geometry, modes = _problem()
    monkeypatch.setattr(
        geometry_device, "project_moving_device",
        lambda *args, **kwargs: pytest.fail("static path called device"))
    radiation_track.project_aperture_track(
        aperture, _FREQUENCIES, receivers, receiver_at, 1000.0)
    with numpy_moving_geometry():
        radiation_track.project_aperture_track(
            aperture, _FREQUENCIES, receivers, receiver_at, 1000.0,
            track_geometry=geometry)
    posed = PosedAperture(
        aperture, np.eye(3), np.array([.03, -.02, .01]),
        np.array([.3, .2, .5]), _FREQUENCIES)
    static = radiation_track.project_aperture_track(
        posed, _FREQUENCIES, receivers, receiver_at, 1000.0,
        effective_modes=modes)
    assert static.shape == (2, len(receivers))
    assert np.all(np.isfinite(static))


def test_unsupported_mode_layout_retains_full_projection(monkeypatch):
    aperture, receivers, receiver_at, geometry, modes = _problem()
    unsupported = np.ones((2, 3), dtype=complex)
    monkeypatch.setattr(
        geometry_device, "project_moving_device",
        lambda *args, **kwargs: pytest.fail("unsupported modes called device"))
    with numpy_moving_geometry(), pytest.raises(
            ValueError, match="could not be broadcast"):
        radiation_track.project_aperture_track(
            aperture, _FREQUENCIES, receivers, receiver_at, 1000.0,
            track_geometry=geometry, effective_modes=unsupported)
