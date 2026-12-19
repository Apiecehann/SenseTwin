"""CPU/native parity for batched moving posed-source retarded distances."""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.physics import (
    radiation_geometry_warp, radiation_moving_geometry_warp as moving,
)
from sensetwin.sensors.audio.pbr_engine.physics.aperture_pose import (
    PosedAperture,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_geometry import (
    _TrackGeometry,
)
from sensetwin.sensors.audio.pbr_engine.physics.posed_track import pose_track
from sensetwin.sensors.audio.pbr_engine.render import native_batch as abi
from sensetwin.sensors.audio.pbr_engine.render.native_moving_distance import (
    moving_distance_job,
)

ROOT = Path(__file__).resolve().parents[3]
CANDIDATES = ((Path(os.environ["PBR_NATIVE_LIB"]),)
              if os.environ.get("PBR_NATIVE_LIB") else
              (ROOT / "build/native/Release/pbr_principled.dll",))


@pytest.fixture(params=CANDIDATES, ids=lambda path: path.parent.parent.name)
def native_batch(request):
    path = request.param
    if not path.is_file():
        pytest.skip("native moving-distance library not available")
    return abi.NativeBatch(C.CDLL(str(path)))


def _rotation(angle):
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0],
                     [0.0, 0.0, 1.0]])


def _problem(track=None, *, nested=False):
    if track is None:
        angles = np.linspace(0.0, 0.03, 5)
        positions = np.column_stack((angles, 0.002 * np.sin(angles), angles))
        quaternions = np.column_stack((
            np.sin(angles / 2.0), np.zeros_like(angles),
            np.zeros_like(angles), np.cos(angles / 2.0)))
        track = pose_track(np.column_stack((positions, quaternions)))
    points = np.array([[0.0, 0.0, 0.0], [0.02, -0.01, 0.03]])
    receivers = np.array([[0.1, 0.2, 0.3], [0.12, 0.18, 0.31],
                          [0.09, 0.22, 0.29], [0.11, 0.19, 0.32]])
    times = np.array([-0.004, 0.0, 0.004, 0.008])

    def receiver_at(values):
        delta = np.column_stack((values * 0.05, values * -0.02,
                                 np.full_like(values, 0.001)))
        return receivers + delta

    geometry = _TrackGeometry(track, times, receiver_at(times), 1000.0)
    if nested:
        first = PosedAperture(None, _rotation(0.31),
                              np.array([0.2, -0.1, 0.3]),
                              receivers[0], np.array([1000.0]))
        second = PosedAperture(None, _rotation(-0.17),
                               np.array([-0.04, 0.2, 0.1]),
                               receivers[0], np.array([1000.0]))
        geometry = second.track_geometry(first.track_geometry(geometry))
    return points, receivers, times, receiver_at, geometry


def _native_inputs(problem, sample_rate=1000.0, minimum=0.0):
    points, receivers, times, receiver_at, geometry = problem
    base, transforms = moving._base_view(geometry)
    local_receiver = moving._local_receiver(
        moving._sampled(receiver_at, times), transforms)
    track = base.pose
    ratio, travel = base.bracket_bound
    ratios = np.full(len(times), ratio)
    travel = np.full(len(times), travel)
    distances = moving._current_distance(
        points, base.local_receiver(local_receiver))
    assert distances is not None
    distances = np.maximum(distances, minimum)
    return (track, points, local_receiver, times, distances, ratios, travel)


def _run(batch, problem, *, sample_rate=1000.0, minimum=0.0):
    arrays = _native_inputs(problem, sample_rate, minimum)
    job, distances, flags = moving_distance_job(
        *arrays, sample_rate=sample_rate, minimum_distance=minimum)
    np.testing.assert_array_equal(batch.run([job]), [0])
    return distances, flags


def _expected(problem, sample_rate=1000.0, minimum=0.0):
    points, receivers, times, receiver_at, geometry = problem
    base, transforms = moving._base_view(geometry)
    local = moving._local_receiver(
        moving._sampled(receiver_at, times), transforms)
    reference = _TrackGeometry(base.pose, times, local, sample_rate)
    distance = radiation_geometry_warp.cpu_tracked_distance(
        points, receivers, times, lambda _values: local,
        sample_rate, reference)
    return np.maximum(distance, minimum)


def test_moving_pose_and_receiver_match_cpu(native_batch):
    problem = _problem()
    actual, flags = _run(native_batch, problem)
    np.testing.assert_array_equal(flags, np.zeros(actual.shape, np.int32))
    np.testing.assert_allclose(actual, _expected(problem), rtol=3e-13,
                               atol=3e-14)


def test_constant_static_pose_matches_cpu(native_batch):
    pose = pose_track(np.tile([0.01, -0.02, 0.03, 0.0, 0.0, 0.0, -1.0],
                              (6, 1)))
    problem = _problem(pose)
    actual, flags = _run(native_batch, problem)
    np.testing.assert_array_equal(flags, 0)
    np.testing.assert_allclose(actual, _expected(problem), rtol=3e-13,
                               atol=3e-14)


def test_nested_static_transforms_match_cpu(native_batch):
    problem = _problem(nested=True)
    actual, flags = _run(native_batch, problem)
    np.testing.assert_array_equal(flags, 0)
    np.testing.assert_allclose(actual, _expected(problem), rtol=3e-13,
                               atol=3e-14)


def test_sign_flipped_quaternion_seam_matches_cpu(native_batch):
    first = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    second = np.array([0.003, 0.0, 0.0, 0.0, 0.0,
                       np.sqrt(0.5), np.sqrt(0.5)])
    flipped = second.copy()
    flipped[3:] *= -1.0
    track = pose_track(np.array([first, first, flipped, second]))
    problem = _problem(track)
    actual, flags = _run(native_batch, problem)
    np.testing.assert_array_equal(flags, 0)
    np.testing.assert_allclose(actual, _expected(problem), rtol=3e-13,
                               atol=3e-14)


@pytest.mark.parametrize("error", (4.0e-10, 5.0e-10))
def test_near_unit_quaternion_matches_normalized_cpu(native_batch, error):
    problem = _problem()
    arrays = list(_native_inputs(problem))
    arrays[0] = arrays[0].copy()
    arrays[0][:, 3:] *= 1.0 + error
    job, distances, flags = moving_distance_job(
        *arrays, sample_rate=1000.0)
    np.testing.assert_array_equal(native_batch.run([job]), [0])
    np.testing.assert_array_equal(flags, 0)
    np.testing.assert_allclose(distances, _expected(problem), rtol=3e-13,
                               atol=3e-14)


def test_near_speed_source_matches_cpu(native_batch):
    track = pose_track(np.array([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0085, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.017, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]))
    problem = _problem(track)
    actual, flags = _run(native_batch, problem, sample_rate=20_000.0)
    np.testing.assert_array_equal(flags, 0)
    np.testing.assert_allclose(actual, _expected(problem, 20_000.0),
                               rtol=3e-13, atol=3e-14)


def test_pose_jump_near_retarded_seam_matches_cpu(native_batch):
    poses = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (961, 1))
    poses[960, 0] = 0.005
    track = pose_track(poses)
    times = np.array([959.0, 960.0, 1239.0]) / 48_000.0
    receivers = np.broadcast_to([2.0, 0.0, 0.0], (len(times), 3)).copy()
    sampler = lambda values: np.broadcast_to(
        [2.0, 0.0, 0.0], values.shape + (3,)).copy()
    geometry = _TrackGeometry(track, times, receivers, 48_000.0)
    problem = (np.zeros((1, 3)), receivers, times, sampler, geometry)
    actual, flags = _run(native_batch, problem, sample_rate=48_000.0)
    np.testing.assert_array_equal(flags, 0)
    np.testing.assert_allclose(actual, _expected(problem, 48_000.0),
                               rtol=3e-13, atol=3e-14)


def test_held_track_uses_hold_bound_and_matches_cpu(native_batch):
    hold = 1600
    poses = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (2 * hold, 1))
    poses[hold:, 0] = 0.02
    track = pose_track(poses)
    times = np.arange(2 * hold) / 48_000.0
    receivers = np.tile([1.0, 0.0, 0.0], (len(times), 1))
    sampler = lambda values: receivers.copy()
    geometry = _TrackGeometry(track, times, receivers, 48_000.0)
    problem = (np.zeros((1, 3)), receivers, times, sampler, geometry)
    actual, flags = _run(native_batch, problem, sample_rate=48_000.0)
    np.testing.assert_array_equal(flags, 0)
    np.testing.assert_allclose(actual, _expected(problem, 48_000.0),
                               rtol=3e-13, atol=3e-14)


def test_minimum_distance_matches_cpu(native_batch):
    problem = _problem()
    actual, flags = _run(native_batch, problem, minimum=2.0)
    np.testing.assert_array_equal(flags, 0)
    np.testing.assert_allclose(actual, _expected(problem, minimum=2.0),
                               rtol=3e-13, atol=3e-14)


def test_invalid_geometry_sets_per_cell_flags(native_batch):
    problem = _problem()
    arrays = list(_native_inputs(problem))
    arrays[4] = arrays[4].copy()
    arrays[4][0, 0] = 0.0
    arrays[5] = arrays[5].copy()
    arrays[5][1] = np.nan
    arrays[2] = arrays[2].copy()
    arrays[2][2, 0] = np.nan
    job, distances, flags = moving_distance_job(
        *arrays, sample_rate=1000.0)
    np.testing.assert_array_equal(native_batch.run([job]), [0])
    assert flags[0, 0] == 1 and np.isnan(distances[0, 0])
    assert np.all(flags[:, 1] == 1) and np.all(np.isnan(distances[:, 1]))
    assert np.all(flags[:, 2] == 1) and np.all(np.isnan(distances[:, 2]))
    assert np.all(flags[:, 3] == 0)


def test_many_calls_execute_in_one_native_batch(native_batch):
    jobs, expected = [], []
    for index in range(6):
        problem = _problem(nested=bool(index % 2))
        minimum = 1.5 * (index >= 3)
        arrays = _native_inputs(problem, minimum=minimum)
        job, _, _ = moving_distance_job(
            *arrays, sample_rate=1000.0, minimum_distance=minimum)
        jobs.append(job)
        expected.append(_expected(problem, minimum=minimum))
    statuses = native_batch.run(jobs)
    np.testing.assert_array_equal(statuses, np.zeros(6, np.int32))
    for job, wanted in zip(jobs, expected):
        payload = job.data.moving_distance
        shape = wanted.shape
        actual = np.ctypeslib.as_array(payload.out_distances, shape=shape)
        flags = np.ctypeslib.as_array(payload.out_flags, shape=shape)
        np.testing.assert_array_equal(flags, 0)
        np.testing.assert_allclose(actual, wanted, rtol=3e-13, atol=3e-14)


def test_job_constructor_rejects_nonunit_quaternion():
    arrays = list(_native_inputs(_problem()))
    arrays[0] = arrays[0].copy()
    arrays[0][0, 3:] *= 2.0
    with pytest.raises(ValueError, match="pose quaternions"):
        moving_distance_job(*arrays, sample_rate=1000.0)


def test_native_rejects_nonunit_quaternion_without_commit(native_batch):
    arrays = list(_native_inputs(_problem()))
    arrays[0] = arrays[0].copy()
    arrays[0][0, 3:] *= 2.0
    track, points, receiver, times, current, ratios, travel = arrays
    shape = current.shape
    distances = np.full(shape, np.nan)
    flags = np.full(shape, 7, dtype=np.int32)
    job = abi.make_job(
        abi.PbrJobKind.MOVING_DISTANCE, sample_rate=1000.0,
        pose_track=track, n_poses=len(track), points=points,
        n_nodes=len(points), receivers=receiver, n_samples=len(times),
        times=times, current=current, ratios=ratios, travel=travel,
        minimum_distance=0.0, out_distances=distances, out_flags=flags)
    with pytest.raises(ValueError, match="rejected input"):
        native_batch.run([job])
    assert np.all(np.isnan(distances))
    np.testing.assert_array_equal(flags, 7)


def test_moving_descriptor_matches_c_abi_layout():
    assert int(abi.PbrJobKind.MOVING_DISTANCE) == 12
    assert int(abi.PbrJobKind.KIND_COUNT) == 14
    assert C.sizeof(abi.PbrMovingDistanceJob) == 104
    assert (C.sizeof(abi.PbrJob), C.sizeof(abi.PbrJobData)) == (200, 184)
    assert abi.PbrJobData.moving_distance.offset == 0
