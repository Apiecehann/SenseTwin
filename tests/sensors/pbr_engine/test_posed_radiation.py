"""Pose-aware assembled radiation preserves projection and modal contracts."""
from __future__ import annotations

import numpy as np
import pytest

from retarded_reference import bisection_distance, clamped_position, point_gain
from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR
from sensetwin.sensors.audio.pbr_engine.physics import radiation_warp
from test_moving_geometry_warp import numpy_moving_geometry
from sensetwin.sensors.audio.pbr_engine.physics.listener import (
    AssemblyRadiationSource,
    RadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_radiation import (
    PosedRadiationSource,
)
from sensetwin.sensors.audio.pbr_engine.physics.radiation import (
    PresetAperture,
    SurfaceAperture,
)

_FREQUENCIES = np.asarray([180.0, 360.0])
_RECEIVER = np.asarray([0.31, -0.17, 0.94])
_Z90 = np.asarray([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
_QZ90 = np.asarray([0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)])


def _aperture(point=(0.0, 0.0, 0.0)):
    return SurfaceAperture(
        np.asarray([point]), np.ones(1),
        [(float(value), 1.0) for value in _FREQUENCIES],
        lambda index, points: np.full(len(points), index + 1.0),
    )


def _default(value, factory):
    return factory() if value is None else value


def _source(apertures=None, anchors=None, amplitudes=None, blocks=None,
            scale=1.0):
    apertures = _default(apertures, lambda: (_aperture(),))
    count = len(apertures)
    anchors = _default(anchors, lambda: (None,) * count)
    amplitudes = _default(amplitudes, lambda: (np.zeros(1),) * count)
    blocks = _default(blocks, lambda: (np.ones((1, 2)),) * count)
    return AssemblyRadiationSource(
        apertures=apertures, offsets={}, blocks=blocks,
        frequencies=_FREQUENCIES, fallback_amplitudes=amplitudes,
        anchors=anchors, mode_count=2, scale=scale,
    )


def _pose(position=(0.0, 0.0, 0.0), quaternion=(0.0, 0.0, 0.0, 1.0)):
    return np.concatenate((np.asarray(position, dtype=float),
                           np.asarray(quaternion, dtype=float)))


def _fixed(receiver):
    return lambda times: np.broadcast_to(
        np.asarray(receiver, dtype=float), np.shape(times) + (3,))


def test_identity_pose_matches_static_and_track_assembly_parity():
    base = _source(scale=np.asarray([2.0, 0.5]))
    poses = np.tile(_pose(), (4, 1))
    posed = PosedRadiationSource(base, poses)
    assert isinstance(posed, RadiationSource)
    np.testing.assert_array_equal(posed.gain(_RECEIVER), base.gain(_RECEIVER))
    receivers = np.tile(_RECEIVER, (4, 1))
    expected = base.gain_track(receivers, _fixed(_RECEIVER), 1000.0)
    np.testing.assert_array_equal(
        posed.gain_track(receivers, _fixed(_RECEIVER), 1000.0), expected)


def test_translation_and_rotation_use_the_inverse_aperture_receiver():
    aperture = _aperture((0.1, -0.2, 0.05))
    base = _source((aperture,))
    translation = np.asarray([1.0, -0.4, 0.3])
    pose = _pose(translation, _QZ90)
    local = _Z90.T @ (_RECEIVER - translation)
    world_from_local = translation + _Z90 @ local
    posed = PosedRadiationSource(base, pose[None, :])
    np.testing.assert_allclose(
        posed.gain(_RECEIVER), base.gain(local), rtol=2.0e-14)
    np.testing.assert_allclose(
        posed.gain(world_from_local), base.gain(local), rtol=2.0e-14)


def test_moving_track_uses_world_root_and_current_receiver_times(monkeypatch):
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    base = _source((_aperture((0.1, 0.0, 0.0)),), blocks=(np.eye(2),),
                   amplitudes=(np.zeros(2),))
    sample_rate, count = 1000.0, 6
    times = np.arange(count) / sample_rate
    source = np.column_stack((20.0 * times, np.full(count, 0.1),
                              np.full(count, 0.2)))
    world_source = source + np.array([0.0, 0.1, 0.0])
    poses = np.column_stack((source, np.tile(_QZ90, (count, 1))))
    receivers = np.column_stack((1.0 + 10.0 * times, np.full(count, 0.3),
                                 np.full(count, 0.5)))
    seen = []

    def raw_receiver_at(values):
        values = np.asarray(values)
        return np.stack((1.0 + 10.0 * values, np.full_like(values, 0.3),
                         np.full_like(values, 0.5)), axis=-1)

    def receiver_at(values):
        seen.append(np.array(values, copy=True))
        return raw_receiver_at(values)

    def source_at(values):
        return clamped_position(world_source, values, sample_rate)

    expected_distance = np.array([
        bisection_distance(source_at, raw_receiver_at, time, 20.0)
        for time in times
    ])
    expected = np.asarray([
        weight * point_gain(world_source[0], frequency, expected_distance)
        for frequency, weight in zip(_FREQUENCIES, (1.0, 2.0))
    ])
    actual = PosedRadiationSource(base, poses).gain_track(
        receivers, receiver_at, sample_rate)
    np.testing.assert_allclose(
        actual, expected, rtol=2.0e-13, atol=1.0e-14)
    assert seen and all(np.array_equal(value, times) for value in seen)
    assert expected_distance[0] == pytest.approx(
        np.sqrt(1.0 + 0.1 ** 2 + 0.3 ** 2), rel=1.0e-14)
    assert times[0] - expected_distance[0] / C_AIR < 0.0


def test_fallback_anchor_moves_with_each_component_pose():
    block = np.asarray([[1.0, 3.0]])
    amplitude = np.asarray([2.0])
    base = _source((None,), anchors=((1.0, 0.0, 0.0),),
                   amplitudes=(amplitude,), blocks=(block,))
    count = 5
    translations = np.column_stack((0.25 * np.arange(count),
                                    np.zeros(count), np.zeros(count)))
    poses = np.column_stack((translations, np.tile(_QZ90, (count, 1))))
    receivers = np.tile([3.0, 1.0, 1.0], (count, 1))
    world = translations + np.asarray([0.0, 1.0, 0.0])
    distances = np.linalg.norm(receivers - world, axis=1)
    expected = (block.T @ amplitude)[:, None] / distances[None, :]
    actual = PosedRadiationSource(base, poses).gain_track(
        receivers, _fixed(receivers[0]), 1000.0)
    np.testing.assert_allclose(actual, expected, rtol=2.0e-14)


def test_distinct_component_poses_follow_base_aperture_order():
    first = _source(blocks=(np.asarray([[1.0, 0.0]]),))
    second = _source(blocks=(np.asarray([[0.0, 1.0]]),))
    base = _source(
        apertures=(first.apertures[0], second.apertures[0]),
        blocks=(first.blocks[0], second.blocks[0]),
    )
    first_pose = _pose((1.0, 0.0, 0.0), _QZ90)
    second_pose = _pose((0.0, 2.0, 0.0))
    posed = PosedRadiationSource(base, (first_pose[None], second_pose[None]))
    expected = first.gain(_Z90.T @ (_RECEIVER - first_pose[:3]))
    expected += second.gain(_RECEIVER - second_pose[:3])
    np.testing.assert_allclose(posed.gain(_RECEIVER), expected, rtol=2.0e-14)


def test_with_scale_composes_with_base_scale_without_mutating_it():
    base = _source(scale=np.asarray([2.0, 3.0]))
    posed = PosedRadiationSource(base, _pose()[None])
    original = posed.gain(_RECEIVER)
    scaled = posed.with_scale(np.asarray([4.0, 0.5]))
    assert scaled.mode_count == posed.mode_count
    np.testing.assert_allclose(
        scaled.gain(_RECEIVER), original * [4.0, 0.5], rtol=2.0e-14)
    np.testing.assert_array_equal(posed.gain(_RECEIVER), original)
    np.testing.assert_array_equal(base.scale, [2.0, 3.0])
    receivers = _RECEIVER[None, :]
    track = posed.gain_track(receivers, _fixed(_RECEIVER), 1000.0)
    scaled_track = scaled.gain_track(receivers, _fixed(_RECEIVER), 1000.0)
    np.testing.assert_allclose(
        scaled_track, track * np.asarray([4.0, 0.5])[:, None], rtol=2.0e-14)


@pytest.mark.parametrize("quaternion", [
    (0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 2.0),
    (0.0, 0.0, np.nan, 1.0),
])
def test_invalid_quaternions_are_rejected(quaternion):
    with pytest.raises(ValueError, match="quaternions|finite"):
        PosedRadiationSource(_source(), _pose(quaternion=quaternion)[None])


@pytest.mark.parametrize("poses", [
    np.zeros((3, 6)),
    np.zeros((3, 8)),
    np.zeros(7),
])
def test_malformed_pose_tracks_are_rejected(poses):
    with pytest.raises(ValueError, match="shape"):
        PosedRadiationSource(_source(), poses)


def test_component_track_count_and_sample_alignment_are_checked():
    base = _source((_aperture(), _aperture()))
    with pytest.raises(ValueError, match="align with base.apertures"):
        PosedRadiationSource(base, (_pose()[None],))
    with pytest.raises(ValueError, match="equal sample counts"):
        PosedRadiationSource(base, (_pose()[None], np.tile(_pose(), (2, 1))))
    receivers = np.tile(_RECEIVER, (2, 1))
    with pytest.raises(ValueError, match="align with receivers"):
        PosedRadiationSource(_source(), _pose()[None]).gain_track(
            receivers, _fixed(_RECEIVER), 1000.0)


def test_unsupported_and_unstated_geometry_fail_explicitly():
    with pytest.raises(ValueError, match="PresetAperture"):
        PosedRadiationSource(_source((PresetAperture([180.0], [1.0]),)),
                             _pose()[None])
    with pytest.raises(ValueError, match="cannot project object"):
        PosedRadiationSource(_source((object(),)), _pose()[None])
    missing = _source((None,), anchors=(None,),
                      amplitudes=(np.ones(1),))
    with pytest.raises(ValueError, match="anchor"):
        PosedRadiationSource(missing, _pose()[None]).gain(_RECEIVER)
    malformed = _source((None,), anchors=((0.0, 0.0),),
                        amplitudes=(np.ones(1),))
    with pytest.raises(ValueError, match="fallback anchor"):
        PosedRadiationSource(malformed, _pose()[None])


def test_receivers_are_never_implicitly_placed():
    posed = PosedRadiationSource(_source(), _pose()[None])
    with pytest.raises(ValueError, match="receiver"):
        posed.gain((0.0, 0.0))
    with pytest.raises(ValueError, match="receivers"):
        posed.gain_track(np.zeros((2, 2)), _fixed(_RECEIVER), 1000.0)


def test_rotating_pose_track_has_a_deterministic_prefix(monkeypatch):
    monkeypatch.setattr(radiation_warp, "_MIN_GPU_ELEMENTS", 10**30)
    count = 8
    angles = np.linspace(0.0, np.pi / 2.0, count)
    quaternions = np.column_stack((np.zeros(count), np.zeros(count),
                                   np.sin(angles / 2.0), np.cos(angles / 2.0)))
    translations = np.column_stack((0.02 * np.arange(count),
                                    np.zeros(count), np.zeros(count)))
    poses = np.column_stack((translations, quaternions))
    original = poses.copy()
    base = _source((_aperture((0.1, 0.0, 0.0)),))
    receivers = np.tile(_RECEIVER, (count, 1))
    with numpy_moving_geometry():
        full = PosedRadiationSource(base, poses).gain_track(
            receivers, _fixed(_RECEIVER), 1000.0)
        prefix = PosedRadiationSource(base, poses[:5]).gain_track(
            receivers[:5], _fixed(_RECEIVER), 1000.0)
    np.testing.assert_array_equal(prefix, full[:, :5])
    np.testing.assert_array_equal(poses, original)
