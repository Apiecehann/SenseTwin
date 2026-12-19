"""Causal tracked point arrivals across verified intervals."""

from dataclasses import replace

import numpy as np
import pytest

from sensetwin.sensors.audio.pbr_engine.core.constants import C_AIR, SR
from sensetwin.sensors.audio.pbr_engine.physics.point_flight import (
    Emission, _Nodes, _roots, receive,
)
from sensetwin.sensors.audio.pbr_engine.render.point_motion import (
    Motion, _poses,
)
from test_native_parity import native_lib
from test_point_readout import _mics, _trial
from test_point_trial import scene


def _pose(z):
    return (0., 0., z, 0., 0., 0., 1.)


def _tracked(scene, dz=0., move=0.):
    poses = {"A.block": (_pose(.02),) * 2,
             "bench.plate": (_pose(0.), _pose(move))}
    receivers = {s.id: (s.pose.position,
                        np.array(s.pose.position) + [0., 0., dz])
                 for s in scene.microphones}
    return replace(scene, motion=Motion(poses, receivers))


def test_static_limit_and_history(native_lib, scene):
    fixed = _mics(scene)
    tracked = _tracked(fixed)
    first = _trial(native_lib, {0: tracked})
    ref = _trial(native_lib, {0: fixed})
    second = _trial(native_lib, {0: tracked}, previous=first)
    tail = _trial(native_lib, {0: fixed}, previous=ref)
    for trial, static in ((first, ref), (second, tail)):
        assert trial.state == static.state
        for mic, pressure in trial.pressure.items():
            np.testing.assert_allclose(pressure, static.pressure[mic],
                                       atol=1.e-14, rtol=1.e-11)
            assert len(trial.pending[mic]) == 1


def test_motion_and_retry(native_lib, scene):
    fixed = _mics(scene)
    first = _trial(native_lib, {0: _tracked(fixed)})
    prior = first.pending[0, "far"][0]
    changed = _tracked(fixed, dz=.1, move=.05)
    second = _trial(native_lib, {0: changed}, previous=first)
    static = _trial(native_lib, {0: _tracked(fixed)}, previous=first)
    assert second.state == static.state
    assert first.pending[0, "far"][0] is prior
    far = second.pressure[0, "far"]
    assert np.any(far[1:100] != static.pressure[0, "far"][1:100])
    # During these samples only prior emissions can reach the receiver.
    other = _trial(native_lib, {0: _tracked(fixed, dz=.1)}, previous=first)
    np.testing.assert_array_equal(far[:100], other.pressure[0, "far"][:100])
    assert np.any(far[300:] != other.pressure[0, "far"][300:])
    retry = _trial(native_lib, {0: changed}, previous=first)
    np.testing.assert_array_equal(far, retry.pressure[0, "far"])


def test_missing_or_discontinuous(native_lib, scene):
    tracked = _tracked(_mics(scene))
    first = _trial(native_lib, {0: tracked})
    motion = tracked.motion
    missing = replace(motion, receivers={})
    with pytest.raises(ValueError, match="microphone"):
        _trial(native_lib, {0: replace(tracked, motion=missing)})
    shifted = _tracked(_mics(scene))
    shifted.motion.sources["bench.plate"] = (_pose(.1),) * 2
    with pytest.raises(ValueError, match="continuous"):
        _trial(native_lib, {0: shifted}, previous=first)


def test_velocity_shift_and_regroup():
    u, v = 31., -13.
    count = 256
    times = np.arange(count + 1) / SR
    pose = _poses((_pose(0.), _pose(u * times[-1])), count)
    receivers = np.zeros((count + 1, 3))
    receivers[:, 2] = .5 + v * times
    points = np.zeros((1, 3))
    distance, emitted = _roots(points, pose, times, receivers)
    exact = ((C_AIR - v) * times - .5) / (C_AIR - u)
    valid = exact >= 0
    np.testing.assert_allclose(emitted[0, valid], exact[valid] * SR,
                               atol=1.e-9, rtol=0.)
    radius = receivers[:, 2] - u * exact
    np.testing.assert_allclose(distance[0, valid], radius[valid])
    omega = np.array([2 * np.pi * 930.])
    motion = np.exp(-1j * omega * times[:-1])[None, :]
    nodes = _Nodes(points, np.ones((1, 1)), pose)
    packet = Emission(0, motion, omega, np.zeros(1), (nodes,))
    pressure = np.zeros(count)
    receive(packet, 0, receivers, pressure)
    expected = np.where(valid, np.cos(omega * exact) / radius, 0.)
    np.testing.assert_allclose(pressure, expected[:-1], atol=2.e-11)
    split = np.zeros(count)
    receive(packet, 0, receivers[:129], split[:128])
    receive(packet, 128, receivers[128:], split[128:])
    np.testing.assert_allclose(split, pressure, atol=2.e-11)


def test_rotation_interpolation_and_boundary():
    count = 512
    angle = .6
    end = (0., 0., 0., 0., 0., np.sin(angle / 2), np.cos(angle / 2))
    poses = _poses((_pose(0.), end), count)
    times = np.arange(count + 1) / SR
    receivers = np.tile([0., .7, 0.], (count + 1, 1))
    points = np.array([[.2, 0., 0.]])
    distance, emission = _roots(points, poses, times, receivers)
    theta = np.maximum(emission, 0.) * angle / count
    expected = np.hypot(.2 * np.cos(theta), .7 - .2 * np.sin(theta))
    np.testing.assert_allclose(distance, expected, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(times * SR - emission[0],
                               distance[0] * SR / C_AIR, atol=1.e-9, rtol=0.)
