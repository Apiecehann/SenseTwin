"""Exercise measured point motion at the automatic observation boundary."""

from dataclasses import replace
from math import hypot

import numpy as np
import pytest

from sensetwin.sensors.audio.automatic_contact_point_binding import _freeze
from sensetwin.sensors.audio.automatic_contact_point_motion import poses
from sensetwin.sensors.audio.automatic_contact_point_scene import (
    render_measured_interval as render, render_observed_interval,
)
from sensetwin.sensors.audio.pbr_engine.core.microphone import MicrophoneFrame
from sensetwin.sensors.audio.pbr_engine.render.native_batch import NativeBatch
from sensetwin.sensors.audio.pbr_engine.render.point_motion import Motion
from sensetwin.sensors.audio.pbr_engine.render.point_wrench import _port
from test_native_parity import native_lib
from test_point_scene import observations
from test_point_stream import _compare
from test_point_trial import scene


def _pose(pose, index):
    angle = .014 * index
    delta = np.array([.0005 * index, 0., 0.])
    position = np.asarray(pose.position_world_m + delta, np.float32)
    rotation = np.asarray((0., 0., np.sin(angle), np.cos(angle)), np.float32)
    return pose._replace(position_world_m=tuple(position),
                         quaternion_world_xyzw=tuple(rotation))


def _event(pose):
    rotation = tuple(map(float, pose.quaternion_world_xyzw))
    norm = hypot(*rotation)
    unit = tuple(v / norm for v in rotation)
    return pose._replace(quaternion_world_xyzw=unit)


def _binding(binding, moving):
    initial = binding.context.event_body_poses[:2]
    start = binding.sample_index * 6
    values = [tuple(_pose(p, i * moving) for p in initial)
              for i in range(start, start + 7)]
    frames = [[(*p.position_world_m, *p.quaternion_world_xyzw) for p in row]
              for row in values[:-1]]
    cols = (_freeze("body_pose_pre", np.array(frames, np.float32)),
            _freeze("pose_body", np.array([p.body_id for p in initial],
                                           np.int32)))
    end = tuple(map(_event, values[-1]))
    context = replace(binding.context, event_body_poses=end)
    return replace(binding, context=context, columns=binding.columns + cols)


def _frame(specs, i):
    poses = tuple(replace(s.pose, position=(.001 * i, 0., s.pose.position[2]))
                  for s in specs)
    return MicrophoneFrame(i / 600, poses)


def _record(obs, moving=True):
    bindings = tuple(_binding(b, moving) for b in obs.point_bindings)
    frames = tuple(_frame(obs.microphones, i) for i in range(25))
    return replace(obs, point_bindings=bindings, duration_s=.04,
                   microphone_frames=frames if moving else ())


def test_exact_rotation_at_boundary(observations):
    a, b = _record(observations[0]).point_bindings
    closing = tuple(poses(a, a.context.registry))[-1]
    opening = next(poses(b, b.context.registry))
    assert closing == opening


def test_jump_rejected(native_lib, observations):
    first = _record(observations[0])
    a, b = first.point_bindings
    jump = replace(a.context, event_body_poses=b.context.event_body_poses)
    broken = replace(first, point_bindings=(replace(a, context=jump), b))
    with pytest.raises(ValueError, match="continuous tracked scene"):
        render(NativeBatch(native_lib), broken, observation_start_s=0.)


def test_static_limit(native_lib, observations):
    batch = NativeBatch(native_lib)
    first = _record(observations[0], False)
    expected = render_observed_interval(batch, first)
    actual = render(batch, first)
    for fixed, tracked in zip(expected, actual, strict=True):
        assert fixed.verified.state == tracked.verified.state
        for key, value in fixed.verified.pressure.items():
            np.testing.assert_allclose(value, tracked.verified.pressure[key],
                                       atol=1.e-13)


def test_moving_boundaries_and_retry(native_lib, observations):
    first, second = map(_record, observations)
    batch = NativeBatch(native_lib)
    both = first.point_bindings + second.point_bindings
    whole = render(batch, replace(first, point_bindings=both),
                   observation_start_s=0.)
    start = render(batch, first, observation_start_s=0.)
    sparse = second.microphone_frames[::2]
    with pytest.raises(ValueError, match="missing microphone boundary"):
        render(batch, replace(second, microphone_frames=sparse),
               previous=start[-1], observation_start_s=0.)
    retry = render(batch, second, previous=start[-1], observation_start_s=0.)
    for a, b in zip(whole, start + retry, strict=True):
        _compare(a.verified, b.verified)
    assert not retry[-1].verified.drives
    assert np.any(retry[-1].verified.pressure[0, "near"])
    assert whole[-1].normals.scenes[0].plan is whole[0].normals.scenes[0].plan
    motion = retry[-1].normals.scenes[0].motion
    assert motion.receivers["near"][-1][0] == .024
    assert motion.sources["A.face"][0][5] == pytest.approx(np.sin(.014 * 23))


def test_missing_evidence(native_lib, observations):
    batch = NativeBatch(native_lib)
    with pytest.raises(ValueError, match="missing step poses"):
        render(batch, observations[0])
    first = _record(observations[0])
    with pytest.raises(ValueError, match="missing absolute"):
        render(batch, first)
    a, b = first.point_bindings
    broken = replace(b, context=replace(b.context, event_body_poses=()))
    with pytest.raises(ValueError, match="missing or duplicate"):
        render(batch, replace(first, point_bindings=(a, broken)),
               observation_start_s=0.)


def test_opening_rotates_force_couple_and_lever(scene):
    group, = scene.plan.groups
    ref = "bench.plate.p"
    origin, linear, angular = _port(group.compiled, ref)
    q = np.sqrt(.5)
    start = (.1, .2, .3, 0., q, 0., q)
    stop = (.2, .3, .4, 0., 0., 0., 1.)
    motion = Motion({"bench.plate": (start, stop)}, {})
    actual = _port(group.compiled, ref, motion)
    rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    plate = next(e for e in group.compiled.spec.elements
                 if e.id == "bench.plate")
    offset = np.subtract(origin, plate.face_position)
    np.testing.assert_allclose(actual[0], rotation @ offset + start[:3])
    np.testing.assert_allclose(actual[1], linear @ rotation.T, atol=1.e-11)
    np.testing.assert_allclose(actual[2], angular @ rotation.T, atol=1.e-11)


def test_measured_directional_readout(native_lib, observations):
    batch = NativeBatch(native_lib)
    scene = _record(observations[0])
    mic, *others = scene.microphones
    directional = replace(mic, model=replace(mic.model, polar_pressure=.5))
    measured = replace(scene, microphones=(directional, *others))
    raw = render(batch, scene, observation_start_s=0.)
    tracked = render(batch, measured, observation_start_s=0.)
    key = 0, mic.id
    for ref, trial in zip(raw, tracked, strict=True):
        assert trial.verified.weighted.keys() == {key}
        np.testing.assert_allclose(
            trial.verified.pressure[key], ref.verified.pressure[key],
            atol=1.e-12)
    last = tracked[-1].verified
    assert np.any(last.weighted[key] != last.pressure[key])
