"""Whole-window posed projection parity, capability, and seam fallbacks."""
from __future__ import annotations

from dataclasses import replace
from contextlib import nullcontext

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_batch,
    radiation_budget,
    radiation_geometry_device as geometry_device,
    radiation_track_device as track_device,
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
from sensetwin.sensors.audio.pbr_engine.physics.graph.element_wall import (
    WallAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.plate_rigid import (
    _Coordinates,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics import (
    posed_radiation, radiation_surfaces, radiation_track,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_static_track import (
    fixed_track_plan,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation_device import (
    DeviceGainTrack,
)
from test_radiation_track_device import _FREQUENCIES, _aperture, cuda_runtime
from test_moving_geometry_warp import numpy_moving_geometry


def _wrapper(kind, aperture):
    if kind in ("surface", "plate", "circular"):
        return aperture, 2
    if kind == "posed":
        return PosedAperture(
            aperture, np.eye(3), np.array([.03, -.02, .01]),
            np.array([.3, .2, .5]), _FREQUENCIES), 2
    if kind == "boundary":
        return BoundaryAperture(aperture, aperture), 4
    if kind == "coordinates":
        return _Coordinates([aperture], aperture), 4
    if kind == "grouped":
        return GroupedAperture([([0, 1], aperture)], 3), 3
    if kind == "frame":
        frame = object.__new__(FrameAperture)
        frame.surface = aperture
        frame.inverse = np.array([[1.0, 0.2], [0.3, 0.8]])
        return frame, 2
    raise AssertionError(kind)


def _case(kind="surface", count=91):
    aperture = _aperture("plate" if kind == "plate" else "surface")
    if kind == "circular":
        aperture = _aperture("circular")
    aperture, columns = _wrapper(kind, aperture)
    rng = np.random.default_rng(733)
    block = rng.normal(size=(columns, len(_FREQUENCIES)))
    block = block + 1j * rng.normal(size=block.shape)
    base = AssemblyRadiationSource(
        apertures=(aperture,), offsets={}, blocks=(block,),
        frequencies=_FREQUENCIES, fallback_amplitudes=(np.zeros(columns),),
        anchors=(None,), mode_count=2, scale=np.array([1.2, 0.7]))
    poses = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (count, 1))
    if count > 10:
        poses[10, 0] = 0.002
    if count > 40:
        poses[40, 0] = 0.004
    if count > 70:
        poses[70, 0] = 0.006
    receiver = np.array([0.32, 0.2, 0.5])
    receivers = np.broadcast_to(receiver, (count, 3))

    def receiver_at(values):
        return np.broadcast_to(receiver, np.shape(values) + (3,))

    return PosedRadiationSource(base, poses), receivers, receiver_at


def _measure(monkeypatch, source, receivers, receiver_at, *,
             numpy_reference=False):
    calls, copies = [], []
    reference = numpy_moving_geometry() if numpy_reference else nullcontext()
    with monkeypatch.context() as patch, reference:
        original = geometry_device.project_moving_device
        copy = DeviceGainTrack.to_host

        def project(*args, **kwargs):
            calls.append((len(args[0]), len(args[2])))
            return original(*args, **kwargs)

        def to_host(track):
            copies.append(track.shape)
            return copy(track)

        patch.setattr(geometry_device, "project_moving_device", project)
        patch.setattr(DeviceGainTrack, "to_host", to_host)
        actual = source.gain_track(receivers, receiver_at, 1000.0)
    return actual, calls, copies


def _batch_measure(monkeypatch, source, receivers, receiver_at, *,
                   backend="auto"):
    metrics, tasks_seen = [], []
    original = radiation_batch.execute_window
    with monkeypatch.context() as patch:
        def execute(tasks, **kwargs):
            tasks_seen.extend(tasks)
            values, result = original(
                tasks, return_metrics=True, **{**kwargs, "backend": backend})
            metrics.append(result)
            return values

        patch.setattr(radiation_batch, "execute_window", execute)
        actual = source.gain_track(receivers, receiver_at, 1000.0)
    return actual, metrics, tasks_seen


@pytest.mark.parametrize("kind", [
    "plate", "circular", "surface", "posed", "boundary", "coordinates",
    "grouped",
])
def test_batch_seams_match_explicit_numpy(cuda_runtime, monkeypatch, kind):
    source, receivers, receiver_at = _case(kind)
    expected, _, _ = _batch_measure(
        monkeypatch, source, receivers, receiver_at, backend="numpy")
    actual, metrics, _tasks = _batch_measure(
        monkeypatch, source, receivers, receiver_at)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert metrics and all(item["backend"] == "warp" for item in metrics)
    assert all(item["launch_count"] == 3 for item in metrics)
    assert all(item["d2h_count"] == 1 for item in metrics)


def test_frame_leaf_matches_explicit_numpy(cuda_runtime, monkeypatch):
    source, receivers, receiver_at = _case("frame")
    expected, _, _ = _batch_measure(
        monkeypatch, source, receivers, receiver_at, backend="numpy")
    actual, _metrics, _tasks = _batch_measure(
        monkeypatch, source, receivers, receiver_at)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)


def test_missing_cuda_hard_fails_instead_of_retaining_seam_path(monkeypatch):
    source, receivers, receiver_at = _case()
    _measure(monkeypatch, source, receivers, receiver_at)
    torch = pytest.importorskip("torch")
    from sensetwin.sensors.audio.pbr_engine.physics import radiation_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(radiation_device, "_RUNTIME", None)
    with pytest.raises(RuntimeError, match="backend=warp device=cuda"):
        _measure(monkeypatch, source, receivers, receiver_at)


def test_unsupported_wall_leaf_retains_seam_projection(monkeypatch):
    source, receivers, receiver_at = _case()
    wall = object.__new__(WallAperture)
    original_track, original_surfaces = (
        radiation_track._surfaces, radiation_surfaces._surfaces)
    surfaces = original_surfaces(source.base.apertures[0], _FREQUENCIES)
    source = PosedRadiationSource(
        replace(source.base, apertures=(wall,)), source.poses)

    def track_surfaces(aperture, values):
        return (surfaces if aperture is wall
                else original_track(aperture, values))

    def surface_surfaces(aperture, values):
        return (surfaces if aperture is wall
                else original_surfaces(aperture, values))

    monkeypatch.setattr(radiation_track, "_surfaces", track_surfaces)
    monkeypatch.setattr(radiation_surfaces, "_surfaces", surface_surfaces)
    expected, _, _ = _batch_measure(
        monkeypatch, source, receivers, receiver_at, backend="numpy")
    actual, _metrics, _tasks = _batch_measure(
        monkeypatch, source, receivers, receiver_at)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert np.all(np.isfinite(actual))


def test_budget_hard_fails_and_column_mismatch_retains_seam_path(monkeypatch):
    source, receivers, receiver_at = _case()
    monkeypatch.setattr(radiation_budget, "_DEVICE_BYTES", 1)
    with pytest.raises(RuntimeError, match="backend=warp device=cuda") as error:
        source.gain_track(receivers, receiver_at, 1000.0)
    assert "budget=" in str(error.value)
    monkeypatch.setattr(radiation_budget, "_DEVICE_BYTES", 2**30)
    geometry = track_device.supported_track_geometry(
        source.base.apertures[0], source.base.frequencies, receivers,
        receiver_at, 1000.0, source.poses[0],
        np.ones((2, 3), dtype=complex))
    assert geometry is None


def test_constant_pose_bypasses_moving_capability(monkeypatch):
    source, receivers, receiver_at = _case(count=3)
    source = PosedRadiationSource(source.base, source.poses[0])
    monkeypatch.setattr(
        posed_radiation, "supported_track_geometry",
        lambda *args: pytest.fail("constant pose queried moving capability"))
    expected = source.gain(receivers[0])[:, None]
    actual = source.gain_track(receivers, receiver_at, 1000.0)
    np.testing.assert_allclose(
        actual, np.broadcast_to(expected, actual.shape),
        rtol=3e-13, atol=3e-14)
    np.testing.assert_array_equal(
        actual, np.broadcast_to(actual[:, :1], actual.shape))


def test_compact_geometry_uses_exact_pose_slice_and_noncontiguous_times(
        cuda_runtime, monkeypatch):
    source, receivers, receiver_at = _case()
    _actual, metrics, tasks = _batch_measure(
        monkeypatch, source, receivers, receiver_at)
    moving = [task for task in tasks if task.get("track_geometry") is not None]
    assert metrics and moving
    assert any(np.any(np.diff(task["times"]) * 1000.0 > 1)
               for task in moving)
    for task in moving:
        pose = task["track_geometry"].pose
        assert any(np.array_equal(pose, source.poses[0][start:start + len(pose)])
                   for start in range(len(source.poses[0]) - len(pose) + 1))


def test_compact_static_runs_reuse_one_projection_per_run(
        cuda_runtime, monkeypatch):
    source, receivers, receiver_at = _case()
    expected, _, _ = _batch_measure(
        monkeypatch, source, receivers, receiver_at, backend="numpy")
    actual, metrics, tasks = _batch_measure(
        monkeypatch, source, receivers, receiver_at)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    static = [task for task in tasks
              if task.get("track_geometry") is None and len(task["times"]) == 1]
    assert metrics and len(static) == 3


@pytest.mark.parametrize("start,stop", [(5, 86), (0, 20)])
def test_compact_clipped_windows_keep_seam_margins(
        cuda_runtime, monkeypatch, start, stop):
    source, receivers, receiver_at = _case(count=91)
    poses = source.poses[0][start:stop].copy()
    if stop == 20:
        poses[2, 0], poses[17, 0] = 0.002, 0.004
    source = PosedRadiationSource(source.base, poses)
    receivers = receivers[start:stop]
    unsafe = fixed_track_plan(
        poses, receivers[0], source.base.apertures[0],
        source.base.frequencies, 1000.0)[2]
    expected, _, _ = _batch_measure(
        monkeypatch, source, receivers, receiver_at, backend="numpy")
    actual, metrics, tasks = _batch_measure(
        monkeypatch, source, receivers, receiver_at)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert metrics and all(item["backend"] == "warp" for item in metrics)
    moving = [task for task in tasks if task.get("track_geometry") is not None]
    assert moving and any(np.any(np.diff(task["times"]) * 1000.0 > 1)
                          for task in moving)
    if stop == 20:
        assert len(unsafe) == len(poses)


def test_compact_device_failure_hard_fails_without_legacy_seams(
        cuda_runtime, monkeypatch):
    source, receivers, receiver_at = _case()

    def unavailable(_tasks):
        raise RuntimeError("no kernel image is available")

    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics."
        "radiation_warp_batch._run_window", unavailable)
    with pytest.raises(RuntimeError, match="backend=warp.*no kernel image"):
        source.gain_track(receivers, receiver_at, 1000.0)
