"""Conservative aperture bounds and local render-window contracts."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.physics.aperture_pose import (
    PosedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.boundary_aperture import (
    BoundaryAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.graph.drive_calibration import (
    GroupedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    PlateAperture, PresetAperture, SurfaceAperture,
)
from sensetwin.sensors.audio.pbr_engine.render import friction, window_bounds
from sensetwin.sensors.audio.pbr_engine.render.listener import (
    ListenerContext, active_listener,
)
from sensetwin.sensors.audio.pbr_engine.render.window_bounds import (
    bound_distance, source_bounds,
)
from sensetwin.sensors.audio.pbr_engine.render.friction_gains import (
    expanded_bank,
)
from sensetwin.sensors.audio.pbr_engine.render.windows import (
    _sample_axis, bank_window, geometry_span, impact_span, propagation_margin,
    render_span,
)


def _surface(x):
    points = np.array(((x, 0.0, 0.0),))
    return SurfaceAperture(
        points, np.ones(1), ((100.0, 1.0),), lambda *_args: np.ones(1))


def _posed(aperture, position=(0.0, 0.0, 0.0)):
    pose = np.array(((*position, 0.0, 0.0, 0.0, 1.0),))
    base = SimpleNamespace(apertures=(aperture,), anchors=(None,))
    return SimpleNamespace(base=base, poses=(pose,))


def _real_posed_source(moving=True):
    aperture = _surface(0.0)
    base = AssemblyRadiationSource(
        (aperture,), {}, (np.ones((1, 1)),), np.array((100.0,)),
        (np.ones(1),), (None,), 1)
    poses = np.tile((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), (5, 1))
    if moving:
        poses[0, 0], poses[-1, 0] = -1.0, 1.0
    return PosedRadiationSource(base, poses)


@dataclass(frozen=True)
class _Bank:
    frequency_hz: np.ndarray
    rt60_s: np.ndarray
    radiation_source: object


def _bank(source):
    return _Bank(np.array((100.0,)), np.array((0.2,)), source)


def _listener():
    positions = np.tile((10.0, 0.0, 0.0), (16, 1))
    rotation = np.tile((0.0, 0.0, 0.0, 1.0), (16, 1))
    return ListenerContext(
        SimpleNamespace(id="mic"), positions, rotation, False)


def test_grouped_aperture_bounds_include_every_child():
    grouped = GroupedAperture((((0,), _surface(1.0)), ((1,), _surface(5.0))), 2)
    bounds = source_bounds(_bank(_posed(grouped, (2.0, 0.0, 0.0))))
    np.testing.assert_array_equal(bounds[0], (-3.0, -5.0, -5.0))
    np.testing.assert_array_equal(bounds[1], (7.0, 5.0, 5.0))


def test_boundary_aperture_bounds_include_base_and_boundary():
    aperture = BoundaryAperture(_surface(1.0), _surface(4.0))
    low, high = source_bounds(_bank(_posed(aperture)))
    np.testing.assert_array_equal(low, (-4.0, -4.0, -4.0))
    np.testing.assert_array_equal(high, (4.0, 4.0, 4.0))


def test_posed_aperture_bounds_apply_local_to_group_transform():
    aperture = PosedAperture(
        _surface(1.0), np.eye(3), np.array((2.0, 0.0, 0.0)),
        np.zeros(3), np.array((100.0,)))
    low, high = source_bounds(_bank(_posed(aperture, (3.0, 0.0, 0.0))))
    np.testing.assert_array_equal(low, (0.0, -3.0, -3.0))
    np.testing.assert_array_equal(high, (6.0, 3.0, 3.0))


def test_plate_bounds_use_full_rectangular_extent():
    aperture = PlateAperture(
        (2.0, 4.0, 1.0), ((1, 1, 100.0, 1.0),),
        lambda *_args: np.ones(1))
    low, high = source_bounds(_bank(_posed(aperture)))
    radius = np.sqrt(5.0)
    np.testing.assert_allclose(low, (-radius, -radius, -radius))
    np.testing.assert_allclose(high, (radius, radius, radius))


def test_fallback_anchor_is_a_rigorous_source_position_bound():
    source = _posed(None, (4.0, 0.0, 0.0))
    source.base.anchors = ((1.0, 2.0, 2.0),)
    low, high = source_bounds(_bank(source))
    np.testing.assert_array_equal(low, (1.0, -3.0, -3.0))
    np.testing.assert_array_equal(high, (7.0, 3.0, 3.0))


def test_empty_pose_track_has_unknown_bounds():
    source = _posed(_surface(1.0))
    source.poses = (np.empty((0, 7)),)
    assert source_bounds(_bank(source)) is None


def test_unknown_aperture_falls_back_to_full_clip_margin():
    aperture = PresetAperture((100.0,), (1.0 + 0.0j,))
    bank = _bank(_posed(aperture))
    assert source_bounds(bank) is None
    assert propagation_margin(_listener(), bank, 4800) == 4800


def test_known_aperture_uses_actual_distance_margin():
    bank = _bank(_posed(_surface(1.0)))
    listener = _listener()
    bounds = source_bounds(bank)
    distance = bound_distance(bounds, listener.position_bounds)
    expected = int(np.ceil(distance * SR / C_AIR)) + 2
    assert propagation_margin(listener, bank, 4800) == expected


def test_render_and_impact_spans_retain_rt60_tail():
    bank = _bank(_posed(_surface(1.0)))
    drive = np.zeros((1, 32))
    drive[:, 4:8] = 1.0
    assert render_span(bank, drive, 100, 20000) == (104, 9708)
    rows = np.array(((0.02, 0.0, 0.0, 0.0, 0.0, 0.0),))
    assert impact_span(rows, bank, 20000, 100) == (960, 10660)
    assert impact_span(rows, bank, 20000, 100, np.zeros(20000)) == (0, 20000)
    assert geometry_span(960, 2000, 100, 4800) == (860, 2000)


def test_position_bounds_are_vectorized_and_cached(monkeypatch):
    source = _real_posed_source()
    calls = []
    original_min, original_max = np.min, np.max

    def record_min(*args, **kwargs):
        calls.append(("min", kwargs.get("axis")))
        return original_min(*args, **kwargs)

    def record_max(*args, **kwargs):
        calls.append(("max", kwargs.get("axis")))
        return original_max(*args, **kwargs)

    monkeypatch.setattr(np, "min", record_min)
    monkeypatch.setattr(np, "max", record_max)
    first = source.position_bounds
    assert source.position_bounds is first
    assert calls == [("min", 0), ("max", 0)]
    np.testing.assert_array_equal(first[0][0], (-1.0, 0.0, 0.0))
    np.testing.assert_array_equal(first[0][1], (1.0, 0.0, 0.0))


def test_source_bounds_reuse_cached_position_extents(monkeypatch):
    bank = _bank(_real_posed_source())
    expected = source_bounds(bank)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("cached source bounds must not rescan poses")

    monkeypatch.setattr(window_bounds, "_bounds", forbidden)
    actual = source_bounds(bank)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])


def test_fixed_pose_flags_are_cached_for_boundary_only_motion(
        monkeypatch):
    moving = _real_posed_source()
    fixed = _real_posed_source(moving=False)
    assert moving.constant_poses == (False,)
    assert fixed.constant_poses == (True,)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("fixed flags must not rescan pose tracks")

    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics.posed_track.constant_pose",
        forbidden)
    token = active_listener.set(_listener())
    try:
        assert not friction._fixed_listener_source(_bank(moving))
        assert friction._fixed_listener_source(_bank(fixed))
    finally:
        active_listener.reset(token)


@pytest.mark.parametrize("window", ["bank", "expanded"])
@pytest.mark.parametrize("start, stop, offset", [
    (0, 4, 0), (2, 4, 0), (4, 8, 2), (0, 2, -5), (8, 10, 0),
])
def test_pose_windows_are_trusted_views_with_clamped_fallback(
        monkeypatch, window, start, stop, offset):
    source = _real_posed_source()
    source.position_bounds
    bank = _bank(source)
    window_start, window_stop = start, stop
    if window == "expanded":
        window_start, window_stop = 0, stop - start
    expected = tuple(np.clip(
        np.arange(window_start, window_stop) - offset, 0, len(track) - 1)
        for track in source.poses)
    expected = tuple(track[indices] for track, indices
                     in zip(source.poses, expected))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("window construction must not revalidate poses")

    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics.posed_track.pose_track",
        forbidden)
    monkeypatch.setattr(
        "sensetwin.sensors.audio.pbr_engine.physics.posed_track.pose_tracks",
        forbidden)
    if window == "bank":
        actual = bank_window(bank, start, stop, offset)
    else:
        actual = expanded_bank(bank, stop - start, offset)
    np.testing.assert_array_equal(actual.radiation_source.poses[0], expected[0])
    np.testing.assert_array_equal(
        actual.radiation_source.position_bounds[0][0],
        np.min(expected[0][:, :3], axis=0))
    np.testing.assert_array_equal(
        actual.radiation_source.position_bounds[0][1],
        np.max(expected[0][:, :3], axis=0))
    assert not actual.radiation_source.poses[0].flags.writeable
    first = window_start - offset
    last = window_stop - offset
    if first >= 0 and last <= len(source.poses[0]):
        assert np.shares_memory(actual.radiation_source.poses[0],
                                source.poses[0])


def test_sample_axis_cache_is_bounded():
    _sample_axis.cache_clear()
    for length in range(40):
        _sample_axis(length)
    assert _sample_axis.cache_info().currsize == 32
    _sample_axis.cache_clear()
