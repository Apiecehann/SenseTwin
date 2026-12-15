"""Whole-window posed projection parity, capability, and seam fallbacks."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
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


def _measure(monkeypatch, source, receivers, receiver_at):
    calls, copies = [], []
    with monkeypatch.context() as patch:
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


@pytest.mark.parametrize("kind,leaves", [
    ("plate", 1), ("circular", 1), ("surface", 1), ("posed", 1),
    ("boundary", 2), ("coordinates", 2), ("grouped", 1), ("frame", 1),
])
def test_compact_seams_match_legacy_with_one_copy_per_leaf(
        cuda_runtime, monkeypatch, kind, leaves):
    source, receivers, receiver_at = _case(kind)
    unsafe = fixed_track_plan(
        source.poses[0], receivers[0], source.base.apertures[0],
        source.base.frequencies, 1000.0)[2]
    with monkeypatch.context() as patch:
        patch.setattr(
            "sensetwin.sensors.audio.pbr_engine.physics.posed_radiation."
            "supported_track_geometry", lambda *args, **kwargs: None)
        expected, seam_calls, seam_copies = _measure(
            patch, source, receivers, receiver_at)
    actual, compact_calls, compact_copies = _measure(
        monkeypatch, source, receivers, receiver_at)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert len(compact_calls) == leaves
    assert all(samples == len(unsafe) for _, samples in compact_calls)
    assert compact_copies == [(2, len(unsafe))] * leaves
    assert len(seam_calls) > len(compact_calls)
    assert all(samples < len(unsafe) for _, samples in seam_calls)
    assert len(seam_copies) > len(compact_calls)


def test_unsupported_wrapper_and_cpu_retain_seam_path(monkeypatch):
    source, receivers, receiver_at = _case()
    expected, compact_calls, compact_copies = _measure(
        monkeypatch, source, receivers, receiver_at)
    monkeypatch.setattr(track_device, "_runtime", lambda: None)
    cpu, cpu_calls, cpu_copies = _measure(
        monkeypatch, source, receivers, receiver_at)
    assert not cpu_calls and not cpu_copies
    np.testing.assert_allclose(cpu, expected, rtol=3e-13, atol=3e-14)
    assert len(compact_calls) == 1 and len(compact_copies) == 1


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
    actual, calls, copies = _measure(
        monkeypatch, source, receivers, receiver_at)
    assert len(calls) == 3 and len(copies) == 3
    assert np.all(np.isfinite(actual))


def test_budget_and_column_mismatch_retain_seam_path(monkeypatch):
    source, receivers, receiver_at = _case()
    monkeypatch.setattr(radiation_budget, "_DEVICE_BYTES", 1)
    expected, calls, copies = _measure(
        monkeypatch, source, receivers, receiver_at)
    assert not calls and not copies
    actual = source.gain_track(receivers, receiver_at, 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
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
    np.testing.assert_array_equal(
        actual, np.broadcast_to(expected, actual.shape))


def test_compact_geometry_uses_full_pose_and_noncontiguous_times(
        cuda_runtime, monkeypatch):
    source, receivers, receiver_at = _case()
    unsafe = fixed_track_plan(
        source.poses[0], receivers[0], source.base.apertures[0],
        source.base.frequencies, 1000.0)[2]
    calls = []
    original = geometry_device.project_moving_device

    def project(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(geometry_device, "project_moving_device", project)
    source.gain_track(receivers, receiver_at, 1000.0)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][1], receivers[unsafe])
    np.testing.assert_array_equal(calls[0][2], unsafe / 1000.0)
    np.testing.assert_array_equal(calls[0][5].pose, source.poses[0])
    assert np.any(np.diff(unsafe) > 1)


def test_compact_static_runs_reuse_one_projection_per_run(
        cuda_runtime, monkeypatch):
    source, receivers, receiver_at = _case()
    static_rows = []
    original = posed_radiation._static_component

    def static(*args, **kwargs):
        static_rows.append(tuple(args[6]))
        return original(*args, **kwargs)

    monkeypatch.setattr(posed_radiation, "_static_component", static)
    with monkeypatch.context() as patch:
        patch.setattr(posed_radiation, "supported_track_geometry",
                      lambda *args, **kwargs: None)
        expected = source.gain_track(receivers, receiver_at, 1000.0)
    legacy_rows = list(static_rows)
    static_rows.clear()
    actual = source.gain_track(receivers, receiver_at, 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert static_rows == legacy_rows
    assert len(static_rows) == 3
    assert all(row[0] == 0.0 for row in static_rows)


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
    with monkeypatch.context() as patch:
        patch.setattr(posed_radiation, "supported_track_geometry",
                      lambda *args, **kwargs: None)
        expected = source.gain_track(receivers, receiver_at, 1000.0)
    actual, calls, copies = _measure(
        monkeypatch, source, receivers, receiver_at)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
    assert calls == [(8, len(unsafe))]
    assert copies == [(2, len(unsafe))]
    if stop == 20:
        assert len(unsafe) == len(poses)


def test_compact_device_failure_retains_legacy_seams(
        cuda_runtime, monkeypatch):
    source, receivers, receiver_at = _case()
    runtime = track_device._runtime
    monkeypatch.setattr(track_device, "_runtime", lambda: None)
    expected = source.gain_track(receivers, receiver_at, 1000.0)
    monkeypatch.setattr(track_device, "_runtime", runtime)
    unsafe = fixed_track_plan(
        source.poses[0], receivers[0], source.base.apertures[0],
        source.base.frequencies, 1000.0)[2]
    original = geometry_device.project_moving_device
    def project(*args, **kwargs):
        if len(args[2]) == len(unsafe):
            raise RuntimeError("no kernel image is available")
        return original(*args, **kwargs)
    monkeypatch.setattr(geometry_device, "project_moving_device", project)
    actual = source.gain_track(receivers, receiver_at, 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-14)
